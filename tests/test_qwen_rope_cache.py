"""Bounded RoPE cache: bit-exact vs apply_rope, fail-closed, LRU."""
import unittest

import numpy as np

from hpsi.qwen_adapter import apply_rope
from hpsi.qwen_rope_cache import RopeCache, build_rope_cache_evidence


def _x(rng, heads, seq, hd):
    return rng.standard_normal((heads, seq, hd)).astype(np.float32)


class TestRopeCache(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_bit_exact_decode_positions(self):
        cache = RopeCache()
        for pos in (0, 1, 255, 256, 4097, 131071):
            x = _x(self.rng, 4, 1, 128)
            got = cache.apply(x, np.array([pos]))
            want = apply_rope(x, np.array([pos]), cache.theta)
            self.assertTrue(np.array_equal(got, want), f"pos {pos}")

    def test_bit_exact_prefill_and_noncontiguous(self):
        cache = RopeCache(head_dim=64, theta=10000.0, max_positions=8192,
                          block_positions=128)
        for positions in (np.arange(512), np.array([3, 1000, 3, 8191, 0])):
            x = _x(self.rng, 8, len(positions), 64)
            got = cache.apply(x, positions)
            want = apply_rope(x, positions, 10000.0)
            self.assertTrue(np.array_equal(got, want))

    def test_hits_misses_and_residency_bound(self):
        cache = RopeCache(block_positions=16, budget_bytes=16 * 128 * 4 * 2)
        self.assertEqual(cache.capacity_blocks, 2)
        x = _x(self.rng, 2, 1, 128)
        cache.apply(x, np.array([0]))    # miss, block 0
        cache.apply(x, np.array([1]))    # hit
        cache.apply(x, np.array([16]))   # miss, block 1
        cache.apply(x, np.array([32]))   # miss, evicts block 0 (LRU)
        s = cache.stats
        self.assertEqual((s.hits, s.misses), (1, 3))
        self.assertEqual(s.blocks_evicted, 1)
        self.assertLessEqual(s.resident_bytes, s.budget_bytes)
        # Evicted block recomputes exactly.
        got = cache.apply(x, np.array([0]))
        self.assertTrue(np.array_equal(
            got, apply_rope(x, np.array([0]), cache.theta)))

    def test_lru_touch_protects_block(self):
        cache = RopeCache(block_positions=16, budget_bytes=16 * 128 * 4 * 2)
        x = _x(self.rng, 1, 1, 128)
        cache.apply(x, np.array([0]))
        cache.apply(x, np.array([16]))
        cache.apply(x, np.array([0]))    # touch block 0 -> block 1 is LRU
        cache.apply(x, np.array([32]))   # evicts block 1, not block 0
        before = cache.stats.blocks_computed
        cache.apply(x, np.array([0]))    # still resident: no recompute
        self.assertEqual(cache.stats.blocks_computed, before)

    def test_fail_closed_constructor(self):
        for kwargs in ({"head_dim": 127}, {"head_dim": 0},
                       {"theta": 0.0}, {"theta": float("nan")},
                       {"theta": float("inf")}, {"max_positions": 0},
                       {"block_positions": 0}, {"budget_bytes": 100},
                       {"head_dim": True}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                RopeCache(**kwargs)

    def test_fail_closed_apply_no_mutation(self):
        cache = RopeCache(max_positions=1024, block_positions=16)
        x = _x(self.rng, 2, 1, 128)
        cache.apply(x, np.array([0]))
        before = cache.stats
        bad = [
            (x, np.array([1024])),                 # out of range
            (x, np.array([-1])),
            (x, np.array([0.0])),                  # float positions
            (x, np.array([True])),                 # bool positions
            (x, np.array([0, 1])),                 # seq mismatch
            (x.astype(np.float64), np.array([0])),  # dtype
            (_x(self.rng, 2, 1, 64), np.array([0])),  # head_dim
            (np.full((2, 1, 128), np.nan, np.float32), np.array([0])),
        ]
        for bx, bp in bad:
            with self.assertRaises(ValueError):
                cache.apply(bx, bp)
        self.assertEqual(cache.stats, before)

    def test_evidence(self):
        ev = build_rope_cache_evidence(decode_steps=64, layers=28)
        self.assertEqual(ev["verdict"], "PASSOU")
        self.assertTrue(ev["bit_exact"])
        self.assertEqual(ev["downloaded_bytes"], 0)
        self.assertEqual(ev["apply_calls"], 64 * 56)
        self.assertLess(ev["cached_trig_rows_computed"],
                        ev["uncached_trig_rows"])


if __name__ == "__main__":
    unittest.main()
