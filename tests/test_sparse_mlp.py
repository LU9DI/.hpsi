"""Tests for hpsi_sparse_mlp (night29 staging, stdlib unittest)."""

import math
import random
import unittest

from hpsi.sparse_mlp import (SparseDownProj, SparseMLPError,
                             sparse_mlp_memory_plan)

rng = random.Random(20261218)
IN, OUT, BLOCK = 96, 40, 16
W = [[rng.uniform(-1, 1) for _ in range(IN)] for _ in range(OUT)]
CAM = tuple(max(abs(W[j][i]) for j in range(OUT)) for i in range(IN))


def oracle(h):
    return [math.fsum(W[j][i] * h[i] for i in range(IN))
            for j in range(OUT)]


def tiles_for(plan):
    out = []
    for b in plan.fetch_blocks:
        lo, hi = b * plan.block_size, min((b + 1) * plan.block_size, IN)
        out.append((b, [row[lo:hi] for row in W]))
    return out


class TestSparseMLP(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(SparseMLPError):
            SparseDownProj(IN, OUT)
        with self.assertRaises(SparseMLPError):
            SparseDownProj(IN, OUT, enabled=False)

    def test_exact_zero_blocks_match_oracle(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [0.0] * IN
        for i in range(16, 32):  # only block 1 active
            h[i] = rng.uniform(-2, 2)
        plan = s.plan(h, BLOCK)
        self.assertEqual(plan.fetch_blocks, (1,))
        self.assertTrue(plan.exact)
        self.assertEqual(plan.certified_error_bound, 0.0)
        y = s.apply(h, plan, tiles_for(plan))
        for a, b in zip(y, oracle(h)):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(plan.fetched_elements, OUT * BLOCK)
        self.assertEqual(plan.dense_elements, OUT * IN)

    def test_all_zero_fetches_nothing(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [0.0] * IN
        plan = s.plan(h, BLOCK)
        self.assertEqual(plan.fetch_blocks, ())
        self.assertEqual(s.apply(h, plan, []), [0.0] * OUT)

    def test_dense_h_fetches_everything(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [1.0] * IN
        plan = s.plan(h, BLOCK)
        self.assertEqual(len(plan.skipped_blocks), 0)
        y = s.apply(h, plan, reversed(tiles_for(plan)))  # any order
        for a, b in zip(y, oracle(h)):
            self.assertAlmostEqual(a, b, places=12)

    def test_eps_mode_certificate_bounds_actual_error(self):
        s = SparseDownProj(IN, OUT, enabled=True, eps=0.01,
                           col_abs_max=CAM)
        h = [rng.uniform(-0.01, 0.01) for _ in range(IN)]
        for i in range(0, 16):
            h[i] = 1.5  # block 0 fetched exactly
        plan = s.plan(h, BLOCK)
        self.assertEqual(plan.fetch_blocks, (0,))
        self.assertFalse(plan.exact)
        y = s.apply(h, plan, tiles_for(plan))
        err = max(abs(a - b) for a, b in zip(y, oracle(h)))
        self.assertLessEqual(err, plan.certified_error_bound)
        self.assertGreater(plan.certified_error_bound, 0.0)

    def test_over_budget_certificate_fails_closed(self):
        s = SparseDownProj(IN, OUT, enabled=True, eps=0.5,
                           col_abs_max=CAM, max_certified_error=1e-9)
        h = [0.4] * IN  # all skippable, bound huge
        with self.assertRaises(SparseMLPError):
            s.plan(h, BLOCK)

    def test_eps_without_metadata_fails_closed(self):
        with self.assertRaises(SparseMLPError):
            SparseDownProj(IN, OUT, enabled=True, eps=0.01)

    def test_stale_plan_rejected(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h1 = [0.0] * IN
        plan = s.plan(h1, BLOCK)
        h2 = [1.0] * IN
        with self.assertRaises(SparseMLPError):
            s.apply(h2, plan, [])

    def test_missing_extra_duplicate_tiles(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [1.0] * IN
        plan = s.plan(h, BLOCK)
        tiles = tiles_for(plan)
        with self.assertRaises(SparseMLPError):
            s.apply(h, plan, tiles[:-1])  # missing
        with self.assertRaises(SparseMLPError):
            s.apply(h, plan, tiles + [tiles[0]])  # duplicate
        h_sparse = [0.0] * IN
        h_sparse[0] = 1.0
        plan2 = s.plan(h_sparse, BLOCK)
        extra = (1, [row[BLOCK:2 * BLOCK] for row in W])
        with self.assertRaises(SparseMLPError):
            s.apply(h_sparse, plan2, tiles_for(plan2) + [extra])
        self.assertEqual(s.stats()["applies"], 0)  # failures not counted

    def test_ragged_and_nonfinite_tiles(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [1.0] * IN
        plan = s.plan(h, BLOCK)
        tiles = tiles_for(plan)
        bad = [(tiles[0][0], [r[:-1] for r in tiles[0][1]])] + tiles[1:]
        with self.assertRaises(SparseMLPError):
            s.apply(h, plan, bad)
        nan_tiles = [(tiles[0][0],
                      [[float("nan")] * BLOCK] + tiles[0][1][1:])] \
            + tiles[1:]
        with self.assertRaises(SparseMLPError):
            s.apply(h, plan, nan_tiles)

    def test_bad_h_and_constructor(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        for bad_h in ([0.0] * (IN - 1), [True] * IN,
                      [float("inf")] * IN, ["x"] * IN):
            with self.assertRaises(SparseMLPError):
                s.plan(bad_h, BLOCK)
        for kwargs in (dict(in_dim=0), dict(out_dim=-1),
                       dict(eps=-0.1), dict(col_abs_max=(1.0,)),
                       dict(col_abs_max=tuple([-1.0] * IN))):
            args = dict(in_dim=IN, out_dim=OUT, enabled=True)
            args.update(kwargs)
            with self.assertRaises(SparseMLPError):
                SparseDownProj(**args)

    def test_partial_last_block(self):
        s = SparseDownProj(50, 8, enabled=True)
        w = [[rng.uniform(-1, 1) for _ in range(50)] for _ in range(8)]
        h = [0.0] * 48 + [2.0, -1.0]  # only last partial block (48..50)
        plan = s.plan(h, 16)
        self.assertEqual(plan.fetch_blocks, (3,))
        tiles = [(3, [row[48:50] for row in w])]
        y = s.apply(h, plan, tiles)
        exp = [math.fsum(w[j][i] * h[i] for i in range(50))
               for j in range(8)]
        for a, b in zip(y, exp):
            self.assertAlmostEqual(a, b, places=12)

    def test_stats_and_memory_plan(self):
        s = SparseDownProj(IN, OUT, enabled=True)
        h = [0.0] * IN
        h[0] = 1.0
        plan = s.plan(h, BLOCK)
        s.apply(h, plan, tiles_for(plan))
        st = s.stats()
        self.assertEqual(st["applies"], 1)
        self.assertEqual(st["elements_fetched"], OUT * BLOCK)
        self.assertEqual(st["dense_materialized"], 0)
        mp = sparse_mlp_memory_plan(11008, 3584, 256)  # Qwen2.5-7B-ish
        self.assertEqual(mp["dense_fetch_bytes"], 11008 * 3584 * 2)
        self.assertEqual(mp["one_block_bytes"], 256 * 3584 * 2)
        self.assertEqual(mp["metadata_bytes"], 11008 * 4)
        self.assertEqual(mp["dense_materialized_bytes"], 0)
        with self.assertRaises(SparseMLPError):
            sparse_mlp_memory_plan(0, 8, 16)


if __name__ == "__main__":
    unittest.main()
