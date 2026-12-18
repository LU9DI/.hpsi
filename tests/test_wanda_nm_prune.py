"""Tests for hpsi_wanda_nm_prune (stdlib unittest; pytest absent)."""
import copy
import math
import random
import unittest

from hpsi.wanda_nm_prune import WandaError, WandaNMPruner


def rand_matrix(rng, rows, cols, sigma=0.05):
    return [[rng.gauss(0, sigma) for _ in range(cols)] for _ in range(rows)]


def rel_mse(pruner, entry, matrix, xs):
    num = den = 0.0
    for x in xs:
        ref = [sum(w * xj for w, xj in zip(row, x)) for row in matrix]
        got = pruner.matvec(entry, x)
        num += sum((a - b) ** 2 for a, b in zip(got, ref))
        den += sum(b * b for b in ref)
    return num / den


class TestWanda(unittest.TestCase):
    def setUp(self):
        self.p = WandaNMPruner(enabled=True)
        self.rng = random.Random(45)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(WandaError):
                WandaNMPruner(enabled=bad)
        with self.assertRaises(WandaError):
            WandaNMPruner()  # default off

    def test_config_invalid(self):
        for kw in (dict(n=4, m=4), dict(n=0), dict(m=17), dict(bits=1),
                   dict(bits=9), dict(n=2.0), dict(bits=True)):
            with self.assertRaises(WandaError):
                WandaNMPruner(enabled=True, **kw)

    def test_keeps_exactly_n_per_group(self):
        w = rand_matrix(self.rng, 8, 64)
        norms = [abs(self.rng.gauss(1, 0.5)) for _ in range(64)]
        e = self.p.encode(w, norms)
        for i in range(8):
            pos = self.p.kept_positions(e, i)
            self.assertEqual(len(pos), 32)
            for g in range(16):
                self.assertEqual(
                    sum(1 for j in pos if g * 4 <= j < g * 4 + 4), 2)

    def test_score_uses_activation_norm(self):
        # Small weight on huge-activation channel must beat big weight
        # on dead channel; magnitude baseline does the opposite.
        w = [[0.01, 1.0, 0.9, 0.0]]
        e = self.p.encode(w, [1000.0, 1.0, 1.0, 1.0])
        self.assertEqual(self.p.kept_positions(e, 0), [0, 1])
        e2 = self.p.encode_magnitude(w)
        self.assertEqual(self.p.kept_positions(e2, 0), [1, 2])

    def test_uniform_norms_equal_magnitude(self):
        w = rand_matrix(self.rng, 6, 32)
        a = self.p.encode(w, [3.7] * 32)
        b = self.p.encode_magnitude(w)
        self.assertEqual(a.combos, b.combos)
        self.assertEqual(a.codes, b.codes)

    def test_wanda_beats_magnitude_skewed(self):
        rows, cols = 32, 128
        w = rand_matrix(self.rng, rows, cols)
        sigma = [30.0 if j % 16 == 0 else 1.0 for j in range(cols)]
        xs = [[self.rng.gauss(0, s) for s in sigma] for _ in range(64)]
        norms = [math.sqrt(sum(x[j] ** 2 for x in xs)) for j in range(cols)]
        ew = self.p.encode(w, norms)
        em = self.p.encode_magnitude(w)
        self.assertEqual(ew.stored_bytes, em.stored_bytes)
        self.assertLess(rel_mse(self.p, ew, w, xs),
                        0.5 * rel_mse(self.p, em, w, xs))

    def test_shifted_norms_hurt(self):
        # Negative: heavy channels move after calibration.
        rows, cols = 32, 128
        w = rand_matrix(self.rng, rows, cols)
        cal = [30.0 if j % 16 == 0 else 1.0 for j in range(cols)]
        dep = [30.0 if j % 16 == 8 else 1.0 for j in range(cols)]
        xs = [[self.rng.gauss(0, s) for s in dep] for _ in range(64)]
        ew = self.p.encode(w, cal)
        em = self.p.encode_magnitude(w)
        self.assertGreater(rel_mse(self.p, ew, w, xs),
                           rel_mse(self.p, em, w, xs))

    def test_matvec_matches_manual(self):
        w = rand_matrix(self.rng, 4, 16)
        e = self.p.encode_magnitude(w)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        got = self.p.matvec(e, x)
        for i in range(4):
            pos = self.p.kept_positions(e, i)
            manual = e.row_scales[i] * sum(
                c * x[j] for c, j in zip(e.codes[i], pos))
            self.assertAlmostEqual(got[i], manual, places=12)
        self.assertEqual(self.p.dense_materialized, 0)

    def test_byte_accounting(self):
        w = rand_matrix(self.rng, 64, 128)
        e = self.p.encode_magnitude(w)
        # kept 64*64 codes*4b + groups 64*32 combos*3b, +fp32 scales
        expect = (4096 * 4 + 2048 * 3 + 7) // 8 + 4 * 64
        self.assertEqual(e.stored_bytes, expect)
        self.assertAlmostEqual(e.bits_per_weight, 8 * expect / 8192)
        d3 = self.p.encode_dense(w, bits=3)
        self.assertGreater(d3.stored_bytes, e.stored_bytes)  # 3bpw > 2.75

    def test_zero_matrix_and_dead_channel(self):
        e = self.p.encode([[0.0] * 8], [0.0] * 8)
        self.assertEqual(self.p.matvec(e, [1.0] * 8), [0.0])
        self.assertEqual(e.stats["pruned_score_energy_fraction"], 0.0)

    def test_fail_closed_inputs(self):
        w = rand_matrix(self.rng, 2, 16)
        for fn in (lambda: self.p.encode(w, None),
                   lambda: self.p.encode(w, [1.0] * 15),
                   lambda: self.p.encode(w, [-1.0] * 16),
                   lambda: self.p.encode([[1.0] * 6], [1.0] * 6),  # %m
                   lambda: self.p.encode([[float("nan")] * 4], [1.0] * 4),
                   lambda: self.p.encode([[True] * 4], [1.0] * 4),
                   lambda: self.p.encode([], []),
                   lambda: self.p.encode([[1.0] * 4, [1.0] * 8],
                                         [1.0] * 4),
                   lambda: self.p.encode_dense(w, bits=1),
                   lambda: self.p.matvec(self.p.encode_magnitude(w),
                                         [1.0] * 3)):
            with self.assertRaises(WandaError):
                fn()

    def test_fail_closed_corrupted_entry(self):
        w = rand_matrix(self.rng, 2, 16)
        base = self.p.encode_magnitude(w)
        x = [0.1] * 16
        for mutate in (
                lambda e: setattr(e, "row_scales", [0.0, 1.0]),
                lambda e: e.combos.__setitem__(0, [99] * 4),
                lambda e: e.codes.__setitem__(0, [99] * 8),
                lambda e: e.codes.__setitem__(0, [0] * 7),
                lambda e: setattr(e, "kind", "bogus")):
            e = copy.deepcopy(base)
            mutate(e)
            with self.assertRaises(WandaError):
                self.p.matvec(e, x)
        other = WandaNMPruner(enabled=True, n=1, m=4)
        with self.assertRaises(WandaError):
            other.matvec(base, x)

    def test_determinism_and_ties(self):
        w = [[0.5, 0.5, 0.5, 0.5]]
        e = self.p.encode_magnitude(w)
        self.assertEqual(self.p.kept_positions(e, 0), [0, 1])  # low offset
        w2 = rand_matrix(self.rng, 4, 32)
        n = [abs(self.rng.gauss(1, 1)) for _ in range(32)]
        self.assertEqual(self.p.encode(w2, n).codes,
                         self.p.encode(w2, n).codes)

    def test_other_nm_patterns(self):
        for n, m in ((1, 4), (3, 4), (2, 8), (4, 8)):
            p = WandaNMPruner(enabled=True, n=n, m=m, bits=3)
            w = rand_matrix(self.rng, 3, 64)
            e = p.encode_magnitude(w)
            self.assertEqual(len(p.kept_positions(e, 0)), 64 * n // m)
            self.assertEqual(len(p.matvec(e, [0.01] * 64)), 3)


if __name__ == "__main__":
    unittest.main()
