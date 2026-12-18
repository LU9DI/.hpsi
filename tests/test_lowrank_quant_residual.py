import copy
import math
import random
import unittest

from hpsi.lowrank_quant_residual import (
    LowRankQuantError, LowRankQuantResidual, byte_plan)


def structured(rows=48, cols=64, true_rank=4, noise=0.01, seed=7):
    rng = random.Random(seed)
    a = [[rng.gauss(0, 1) for _ in range(true_rank)] for _ in range(rows)]
    b = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(true_rank)]
    return [[sum(a[i][k] * b[k][j] for k in range(true_rank)) / math.sqrt(true_rank)
             + rng.gauss(0, noise) for j in range(cols)] for i in range(rows)]


def gaussian(rows=48, cols=64, seed=7):
    rng = random.Random(seed)
    return [[rng.gauss(0, 0.2) for _ in range(cols)] for _ in range(rows)]


def rel_frob(w, enc):
    return enc.frobenius_error / math.sqrt(sum(v * v for r in w for v in r))


class TestLowRankQuantResidual(unittest.TestCase):
    def test_opt_in_required(self):
        with self.assertRaises(LowRankQuantError):
            LowRankQuantResidual.encode(gaussian(8, 8), rank=2)
        with self.assertRaises(LowRankQuantError):
            LowRankQuantResidual.encode(gaussian(8, 8), enabled=1, rank=2)

    def test_structured_beats_plain_int4_at_fewer_bytes(self):
        # Shape large enough that factor overhead amortizes (at 48x64 it
        # does not -- see benchmark negative on small shapes).
        w = structured(192, 256)
        plain = LowRankQuantResidual.encode(w, enabled=True, rank=0, bits=4, group_size=32)
        split = LowRankQuantResidual.encode(w, enabled=True, rank=6, bits=3,
                                            group_size=32, iterations=30)
        self.assertLess(split.byte_plan()["total_bytes"], plain.byte_plan()["total_bytes"])
        self.assertLess(rel_frob(w, split), rel_frob(w, plain))

    def test_full_rank_negative_overhead_not_hidden(self):
        # Honest negative: on full-rank noise the split must NOT claim a
        # win -- either more bytes or worse error than plain int4.
        w = gaussian()
        plain = LowRankQuantResidual.encode(w, enabled=True, rank=0, bits=4, group_size=32)
        split = LowRankQuantResidual.encode(w, enabled=True, rank=6, bits=3, group_size=32)
        wins_both = (split.byte_plan()["total_bytes"] <= plain.byte_plan()["total_bytes"]
                     and rel_frob(w, split) < rel_frob(w, plain))
        self.assertFalse(wins_both)

    def test_exact_certificate_and_row_bounds(self):
        w = structured(32, 40, true_rank=3)
        enc = LowRankQuantResidual.encode(w, enabled=True, rank=5, bits=3, group_size=16)
        rng = random.Random(1)
        for _ in range(20):
            x = [rng.gauss(0, 1) for _ in range(40)]
            y = [sum(w[i][j] * x[j] for j in range(40)) for i in range(32)]
            yh = enc.matvec(x)
            bounds = enc.row_error_bounds(x)
            for i in range(32):
                self.assertLessEqual(abs(y[i] - yh[i]), bounds[i] + 1e-9)
        # Certificate recomputed independently from entries matches.
        again = LowRankQuantResidual.from_entries(enc.to_entries(), w=w)
        self.assertAlmostEqual(again.frobenius_error, enc.frobenius_error, places=9)

    def test_alternation_never_worse_than_single_pass(self):
        w = structured()
        one = LowRankQuantResidual.encode(w, enabled=True, rank=6, bits=3,
                                          group_size=32, alternations=0)
        alt = LowRankQuantResidual.encode(w, enabled=True, rank=6, bits=3,
                                          group_size=32, alternations=2)
        self.assertLessEqual(alt.frobenius_error, one.frobenius_error + 1e-12)
        self.assertEqual(alt.byte_plan(), one.byte_plan())

    def test_rank0_is_plain_group_quantization(self):
        w = gaussian(16, 24)
        enc = LowRankQuantResidual.encode(w, enabled=True, rank=0, bits=4, group_size=8)
        self.assertEqual(enc.rank, 0)
        self.assertEqual(enc.byte_plan()["factors_bytes"], 0)
        self.assertTrue(all(-8 <= c <= 7 for r in enc.codes for c in r))

    def test_exact_low_rank_matrix_near_zero_error(self):
        w = structured(24, 32, true_rank=3, noise=0.0)
        enc = LowRankQuantResidual.encode(w, enabled=True, rank=3, bits=2, group_size=16)
        self.assertLess(rel_frob(w, enc), 1e-6)

    def test_zero_matrix(self):
        enc = LowRankQuantResidual.encode([[0.0] * 8 for _ in range(6)],
                                          enabled=True, rank=2, bits=3, group_size=4)
        self.assertEqual(enc.frobenius_error, 0.0)
        self.assertEqual(enc.matvec([1.0] * 8), [0.0] * 6)

    def test_partial_group_and_determinism(self):
        w = gaussian(10, 30)
        a = LowRankQuantResidual.encode(w, enabled=True, rank=3, bits=3, group_size=16)
        b = LowRankQuantResidual.encode(w, enabled=True, rank=3, bits=3, group_size=16)
        self.assertEqual(a.to_entries(), b.to_entries())
        self.assertEqual(len(a.scales[0]), 2)

    def test_fail_closed_inputs(self):
        w = gaussian(8, 8)
        bad = [
            dict(rank=8), dict(rank=-1), dict(rank=True), dict(bits=1),
            dict(bits=9), dict(group_size=0), dict(alternations=5),
            dict(iterations=0),
        ]
        for kw in bad:
            with self.assertRaises(LowRankQuantError, msg=str(kw)):
                LowRankQuantResidual.encode(w, enabled=True, **{"rank": 2, **kw})
        for bad_w in ([], [[1.0], [1.0, 2.0]], [[float("nan")]], [[True]], "x"):
            with self.assertRaises(LowRankQuantError):
                LowRankQuantResidual.encode(bad_w, enabled=True, rank=0)
        enc = LowRankQuantResidual.encode(w, enabled=True, rank=2)
        for bad_x in ([1.0] * 7, [float("inf")] * 8, [True] * 8):
            with self.assertRaises(LowRankQuantError):
                enc.matvec(bad_x)

    def test_corrupt_entries_rejected_and_unverified_bound_is_inf(self):
        w = structured(16, 24, true_rank=2)
        enc = LowRankQuantResidual.encode(w, enabled=True, rank=3, bits=3, group_size=8)
        unverified = LowRankQuantResidual.from_entries(enc.to_entries())
        self.assertTrue(math.isinf(unverified.frobenius_error))
        for mutate in (
            lambda e: e["codes"][0].__setitem__(0, 99),
            lambda e: e["scales"][0].__setitem__(0, -1.0),
            lambda e: e["U"].pop(),
            lambda e: e.__delitem__("V"),
            lambda e: e["codes"][0].__setitem__(0, True),
        ):
            entries = copy.deepcopy(enc.to_entries())
            mutate(entries)
            with self.assertRaises(LowRankQuantError):
                LowRankQuantResidual.from_entries(entries)

    def test_byte_plan_formula(self):
        plan = byte_plan(3584, 3584, rank=16, bits=3, group_size=64)
        self.assertEqual(plan["codes_bytes"], 3584 * 3584 * 3 // 8)
        self.assertEqual(plan["factors_bytes"], 16 * 7168 * 2)
        plain4 = byte_plan(3584, 3584, rank=0, bits=4, group_size=64)
        self.assertLess(plan["total_bytes"], plain4["total_bytes"])
        with self.assertRaises(LowRankQuantError):
            byte_plan(0, 8, 0, 4, 64)


if __name__ == "__main__":
    unittest.main()
