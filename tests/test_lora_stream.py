import math
import random
import unittest

from hpsi.lora_stream import LoRAStream, LoRAStreamError, lora_memory_plan


def dense_delta(x, A, B, scale):
    h = [math.fsum(A[r][j] * x[j] for j in range(len(x))) for r in range(len(A))]
    return [scale * math.fsum(B[i][r] * h[r] for r in range(len(A)))
            for i in range(len(B))]


def tiles_a(A, width, order=None):
    idx = list(range(0, len(A[0]), width))
    if order:
        idx = [idx[i] for i in order]
    return [(s, [row[s:s + width] for row in A]) for s in idx]


def tiles_b(B, height, order=None):
    idx = list(range(0, len(B), height))
    if order:
        idx = [idx[i] for i in order]
    return [(s, B[s:s + height]) for s in idx]


class TestLoRAStream(unittest.TestCase):
    def setUp(self):
        rng = random.Random(28)
        self.in_d, self.out_d, self.rank = 24, 18, 4
        self.A = [[rng.uniform(-1, 1) for _ in range(self.in_d)]
                  for _ in range(self.rank)]
        self.B = [[rng.uniform(-1, 1) for _ in range(self.rank)]
                  for _ in range(self.out_d)]
        self.x = [rng.uniform(-1, 1) for _ in range(self.in_d)]

    def make(self, **kw):
        return LoRAStream(self.in_d, self.out_d, self.rank,
                          enabled=True, **kw)

    def test_opt_in_required(self):
        with self.assertRaises(LoRAStreamError):
            LoRAStream(self.in_d, self.out_d, self.rank)
        with self.assertRaises(LoRAStreamError):
            LoRAStream(self.in_d, self.out_d, self.rank, enabled=1)

    def test_exact_vs_dense_oracle(self):
        got = self.make(alpha=8.0).apply(
            self.x, tiles_a(self.A, 7), tiles_b(self.B, 5))
        exp = dense_delta(self.x, self.A, self.B, 2.0)
        for g, e in zip(got, exp):
            self.assertAlmostEqual(g, e, places=12)

    def test_default_alpha_scale_one(self):
        got = self.make().apply(self.x, tiles_a(self.A, 24), tiles_b(self.B, 18))
        exp = dense_delta(self.x, self.A, self.B, 1.0)
        self.assertEqual(len(got), self.out_d)
        for g, e in zip(got, exp):
            self.assertAlmostEqual(g, e, places=12)

    def test_tile_order_and_generators(self):
        a = tiles_a(self.A, 6, order=[3, 1, 0, 2])
        b = tiles_b(self.B, 6, order=[2, 0, 1])
        got = self.make(alpha=4.0).apply(self.x, iter(a), (t for t in b))
        exp = dense_delta(self.x, self.A, self.B, 1.0)
        for g, e in zip(got, exp):
            self.assertAlmostEqual(g, e, places=12)

    def test_stats_no_dense(self):
        s = self.make()
        s.apply(self.x, tiles_a(self.A, 8), tiles_b(self.B, 9))
        self.assertEqual(s.stats["dense_delta_materialized"], 0)
        self.assertEqual(s.stats["a_tiles"], 3)
        self.assertEqual(s.stats["b_tiles"], 2)
        self.assertEqual(s.stats["peak_tile_elems"], 36)  # B tile 9x4
        self.assertEqual(s.stats["applies"], 1)

    def test_gap_a_fails_closed(self):
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, tiles_a(self.A, 8)[:2],
                              tiles_b(self.B, 9))

    def test_overlap_b_fails_closed(self):
        b = tiles_b(self.B, 9) + [(0, self.B[:1])]
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, tiles_a(self.A, 8), b)

    def test_overrun_and_bad_start(self):
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, [(20, [r[:8] for r in self.A])],
                              tiles_b(self.B, 9))
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, [(-1, self.A)], tiles_b(self.B, 9))

    def test_nonfinite_bool_and_ragged(self):
        bad = [row[:] for row in self.A]; bad[0][0] = float("nan")
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, [(0, bad)], tiles_b(self.B, 9))
        bad2 = [row[:] for row in self.B]; bad2[0][0] = True
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, tiles_a(self.A, 24), [(0, bad2)])
        with self.assertRaises(LoRAStreamError):
            self.make().apply(self.x, [(0, [[1.0], [1.0, 2.0]] + self.A[2:])],
                              tiles_b(self.B, 9))

    def test_shape_errors(self):
        with self.assertRaises(LoRAStreamError):  # x wrong length
            self.make().apply(self.x[:-1], tiles_a(self.A, 8), tiles_b(self.B, 9))
        with self.assertRaises(LoRAStreamError):  # A wrong rank rows
            self.make().apply(self.x, [(0, self.A[:2])], tiles_b(self.B, 9))
        with self.assertRaises(LoRAStreamError):  # B row != rank
            self.make().apply(self.x, tiles_a(self.A, 24),
                              [(0, [[1.0] * 3] * self.out_d)])
        with self.assertRaises(LoRAStreamError):  # empty B tile
            self.make().apply(self.x, tiles_a(self.A, 24), [(0, [])])

    def test_constructor_validation(self):
        for kw in [dict(in_dim=0), dict(rank=99), dict(alpha=0),
                   dict(alpha=float("inf")), dict(in_dim=True)]:
            args = dict(in_dim=self.in_d, out_dim=self.out_d,
                        rank=self.rank, enabled=True)
            args.update(kw)
            with self.assertRaises(LoRAStreamError):
                LoRAStream(**args)

    def test_failed_apply_does_not_count(self):
        s = self.make()
        with self.assertRaises(LoRAStreamError):
            s.apply(self.x, [], tiles_b(self.B, 9))
        self.assertEqual(s.stats["applies"], 0)

    def test_memory_plan_qwen_geometry(self):
        plan = lora_memory_plan(3584, 3584, 16)
        self.assertEqual(plan["dense_delta_bytes"], 51_380_224)
        self.assertEqual(plan["adapter_bytes"], 458_752)
        self.assertEqual(plan["ratio_dense_over_adapter"], 112.0)
        self.assertEqual(plan["dense_delta_materialized"], 0)

    def test_memory_plan_validation(self):
        with self.assertRaises(LoRAStreamError):
            lora_memory_plan(8, 8, 9)
        with self.assertRaises(LoRAStreamError):
            lora_memory_plan(8, 8, 2, bytes_per_elem=0)


if __name__ == "__main__":
    unittest.main()
