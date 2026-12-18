"""Tests for hpsi_heavy_hitter_kv (synthetic, stdlib unittest)."""
import math
import random
import unittest

from hpsi.heavy_hitter_kv import HeavyHitterKVPolicy


class TestHeavyHitterKV(unittest.TestCase):
    def test_capacity_bound_and_score_memory_bounded(self):
        rng = random.Random(7)
        pol = HeavyHitterKVPolicy(capacity=32, sink_size=4, recent_size=8)
        for pos in range(500):
            masses = {p: rng.random() for p in pol.retained}
            plan = pol.step(pos, masses)
            self.assertLessEqual(len(plan.keep), 32)
            self.assertLessEqual(pol.score_entries, 32)
        self.assertEqual(pol.evicted_count, 500 - len(pol.retained))

    def test_sink_and_recent_never_evicted(self):
        pol = HeavyHitterKVPolicy(capacity=16, sink_size=3, recent_size=5)
        for pos in range(200):
            plan = pol.step(pos)  # zero mass everywhere: worst case ties
            for sink in range(min(3, pos + 1)):
                self.assertIn(sink, plan.keep)
            for recent in range(max(0, pos - 4), pos + 1):
                self.assertIn(recent, plan.keep)

    def test_needle_retained_unlike_positional_window(self):
        # Position 10 receives heavy mass early, then nothing; a purely
        # positional sink+recent window would evict it, HH must keep it.
        pol = HeavyHitterKVPolicy(capacity=32, sink_size=2, recent_size=8)
        for pos in range(300):
            masses = {10: 5.0} if 10 in pol.retained and pos < 30 else {}
            pol.step(pos, masses)
        self.assertIn(10, pol.retained)
        self.assertAlmostEqual(pol.score(10), 5.0 * 19)  # steps 11..29

    def test_lowest_mass_evicted_tie_oldest_first(self):
        pol = HeavyHitterKVPolicy(capacity=4, sink_size=0, recent_size=1)
        pol.step(0, {0: 1.0})
        pol.step(1, {1: 1.0})
        pol.step(2, {2: 9.0})
        pol.step(3, {3: 9.0})
        plan = pol.step(4, {4: 9.0})  # evictable {0,1,2,3}, tie 0/1 -> 0
        self.assertEqual(plan.evicted, (0,))
        plan = pol.step(5, {5: 9.0})
        self.assertEqual(plan.evicted, (1,))

    def test_exact_mass_accounting(self):
        pol = HeavyHitterKVPolicy(capacity=3, sink_size=0, recent_size=1)
        pol.step(0, {0: 2.0})
        pol.step(1, {1: 3.0})
        pol.step(2, {2: 4.0})
        pol.step(3, {3: 5.0})  # evicts 0 with mass 2.0
        self.assertEqual(pol.total_mass, 14.0)
        self.assertEqual(pol.evicted_mass, 2.0)
        self.assertAlmostEqual(pol.evicted_mass_fraction, 2.0 / 14.0)
        self.assertEqual(pol.retained_bytes(100), 300)

    def test_fail_closed_validation(self):
        with self.assertRaises(ValueError):
            HeavyHitterKVPolicy(capacity=8, sink_size=5, recent_size=4)
        with self.assertRaises(ValueError):
            HeavyHitterKVPolicy(capacity=0)
        pol = HeavyHitterKVPolicy(capacity=4, sink_size=1, recent_size=1)
        pol.step(0)
        with self.assertRaises(ValueError):
            pol.step(0)  # not increasing
        with self.assertRaises(ValueError):
            pol.step(1, {99: 1.0})  # mass for non-retained
        with self.assertRaises(ValueError):
            pol.step(1, {0: -1.0})
        with self.assertRaises(ValueError):
            pol.step(1, {0: math.inf})
        with self.assertRaises(ValueError):
            pol.step(1, {0: math.nan})
        # Failed steps must not have mutated state (atomic step).
        self.assertEqual(pol.retained, (0,))
        pol.step(1, {0: 1.0})
        self.assertEqual(pol.retained, (0, 1))

    def test_evicted_position_cannot_return_or_receive_mass(self):
        pol = HeavyHitterKVPolicy(capacity=2, sink_size=0, recent_size=1)
        pol.step(0)
        pol.step(1)
        pol.step(2)  # evicts 0 (tie, oldest)
        self.assertNotIn(0, pol.retained)
        with self.assertRaises(ValueError):
            pol.step(3, {0: 1.0})
        with self.assertRaises(KeyError):
            pol.score(0)


if __name__ == "__main__":
    unittest.main()
