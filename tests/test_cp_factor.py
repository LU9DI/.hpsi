"""Tests for hpsi_cp_factor (stdlib unittest; pytest absent in this env)."""

import math
import random
import unittest
from dataclasses import replace

from hpsi.cp_factor import (
    HEADER_BYTES,
    CpRefused,
    plan_cp,
    reconstruct,
    slice_matvec,
    verify_certificate,
)

SEED = 20261218


def planted(shape=(12, 12, 6), rank=4, noise=0.0, seed=SEED):
    rng = random.Random(seed)
    d1, d2, d3 = shape
    a = [[rng.gauss(0, 1) for _ in range(rank)] for _ in range(d1)]
    b = [[rng.gauss(0, 1) for _ in range(rank)] for _ in range(d2)]
    c = [[rng.gauss(0, 1) for _ in range(rank)] for _ in range(d3)]
    tensor = [[[sum(a[i][r] * b[j][r] * c[k][r] for r in range(rank))
                + (rng.gauss(0, noise) if noise else 0.0)
                for k in range(d3)] for j in range(d2)] for i in range(d1)]
    return tensor


def gaussian(shape=(12, 12, 6), seed=SEED + 1):
    rng = random.Random(seed)
    d1, d2, d3 = shape
    return [[[rng.gauss(0, 1) for _ in range(d3)]
             for _ in range(d2)] for _ in range(d1)]


class TestCpFactor(unittest.TestCase):
    def test_opt_in_strict_everywhere(self):
        t = planted()
        plan = plan_cp(t, 0.0, enabled=True)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_cp(t, 0.0, enabled=bad)
            with self.assertRaises(ValueError):
                reconstruct(plan, enabled=bad)
            with self.assertRaises(ValueError):
                slice_matvec(plan, 0, [0.0] * 12, enabled=bad)
            with self.assertRaises(ValueError):
                verify_certificate(t, plan, enabled=bad)
        with self.assertRaises(ValueError):  # default is off
            plan_cp(t, 0.0)

    def test_planted_exact_recovery(self):
        t = planted(rank=4)
        plan = plan_cp(t, 0.0, enabled=True)
        self.assertLessEqual(plan.rank, 4)
        self.assertLess(plan.rel_error, 1e-9)
        self.assertEqual(plan.stored_bytes,
                         HEADER_BYTES + plan.rank * (12 + 12 + 6) * 2)
        self.assertEqual(plan.dense_bytes, 12 * 12 * 6 * 2)
        self.assertLess(plan.stored_bytes, plan.dense_bytes)

    def test_slice_matvec_matches_dense_slice(self):
        t = planted(rank=4)
        plan = plan_cp(t, 0.0, enabled=True)
        rng = random.Random(7)
        x = [rng.gauss(0, 1) for _ in range(12)]
        for k in (0, 3, 5):
            got = slice_matvec(plan, k, x, enabled=True)
            want = [sum(t[i][j][k] * x[j] for j in range(12)) for i in range(12)]
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, delta=1e-8)

    def test_slice_matvec_matches_reconstruction_lossy(self):
        t = planted(rank=4, noise=0.05)
        plan = plan_cp(t, 0.10, enabled=True)
        approx = reconstruct(plan, enabled=True)
        x = [0.1 * (j - 6) for j in range(12)]
        got = slice_matvec(plan, 2, x, enabled=True)
        want = [sum(approx[i][j][2] * x[j] for j in range(12)) for i in range(12)]
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, delta=1e-12)

    def test_zero_tensor(self):
        t = [[[0.0] * 4 for _ in range(8)] for _ in range(8)]
        plan = plan_cp(t, 0.0, enabled=True)
        self.assertEqual((plan.rank, plan.rel_error), (1, 0.0))
        self.assertEqual(slice_matvec(plan, 0, [1.0] * 8, enabled=True),
                         tuple([0.0] * 8))

    def test_gaussian_refused_tight_accepted_loose_exact(self):
        t = gaussian()
        with self.assertRaises(CpRefused):
            plan_cp(t, 0.10, enabled=True)
        plan = plan_cp(t, 0.90, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.90)
        self.assertAlmostEqual(verify_certificate(t, plan, enabled=True),
                               plan.rel_error, delta=1e-12)

    def test_noise_zero_target_refused_declared_target_met(self):
        t = planted(rank=4, noise=0.01)
        with self.assertRaises(CpRefused):
            plan_cp(t, 0.0, enabled=True)
        plan = plan_cp(t, 0.10, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.10)

    def test_exact_but_not_smaller_refused(self):
        # 2x2x2 rank-1: stored = 16 + 1*6*2 = 28 B >= dense 16 B.
        t = [[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]]
        with self.assertRaises(CpRefused):
            plan_cp(t, 0.0, enabled=True)

    def test_max_rank_cap_respected(self):
        t = planted(rank=4)
        with self.assertRaises(CpRefused):
            plan_cp(t, 0.0, max_rank=2, enabled=True)
        with self.assertRaises(ValueError):
            plan_cp(t, 0.0, max_rank=0, enabled=True)
        with self.assertRaises(ValueError):
            plan_cp(t, 0.0, max_rank=True, enabled=True)

    def test_certificate_refuses_tampering(self):
        t = planted(rank=4)
        plan = plan_cp(t, 0.0, enabled=True)
        self.assertAlmostEqual(verify_certificate(t, plan, enabled=True),
                               plan.rel_error, delta=1e-12)
        with self.assertRaises(ValueError):
            verify_certificate(t, replace(plan, rel_error=0.5), enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(t, replace(plan, stored_bytes=plan.stored_bytes - 2),
                               enabled=True)
        other = gaussian()
        with self.assertRaises(ValueError):
            verify_certificate(other, plan, enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(t[:6], plan, enabled=True)

    def test_invalid_inputs(self):
        t = planted()
        for bad_target in (1.0, -0.1, float("nan"), float("inf"), True, "0.1"):
            with self.assertRaises(ValueError):
                plan_cp(t, bad_target, enabled=True)
        for bad_bpv in (3, 2.0, True, 0):
            with self.assertRaises(ValueError):
                plan_cp(t, 0.1, bytes_per_value=bad_bpv, enabled=True)
        ragged = [[[1.0, 2.0]], [[1.0]]]
        for bad_tensor in (ragged, [[1.0, 2.0], [3.0, 4.0]],
                           [[[True] * 4] * 4] * 4,
                           [[[float("inf")] * 4] * 4] * 4,
                           [[[1.0] * 33] * 2] * 2, [], None):
            with self.assertRaises(ValueError):
                plan_cp(bad_tensor, 0.1, enabled=True)

    def test_slice_and_plan_validation(self):
        t = planted()
        plan = plan_cp(t, 0.0, enabled=True)
        for bad_k in (-1, 6, 1.0, True):
            with self.assertRaises(ValueError):
                slice_matvec(plan, bad_k, [0.0] * 12, enabled=True)
        for bad_x in ([0.0] * 11, [float("nan")] * 12, [True] * 12, None):
            with self.assertRaises(ValueError):
                slice_matvec(plan, 0, bad_x, enabled=True)
        with self.assertRaises(ValueError):
            reconstruct(replace(plan, rank=plan.rank + 1), enabled=True)
        with self.assertRaises(ValueError):
            reconstruct("not a plan", enabled=True)

    def test_deterministic(self):
        t = planted(rank=4, noise=0.01)
        self.assertEqual(plan_cp(t, 0.10, enabled=True),
                         plan_cp(t, 0.10, enabled=True))

    def test_monotone_target_storage(self):
        t = planted(rank=4, noise=0.05)
        loose = plan_cp(t, 0.30, enabled=True)
        tight = plan_cp(t, 0.10, enabled=True)
        self.assertLessEqual(loose.stored_bytes, tight.stored_bytes)
        self.assertLessEqual(tight.rel_error, 0.10)

    def test_bytes_per_value_one(self):
        t = planted(rank=4)
        plan = plan_cp(t, 0.0, bytes_per_value=1, enabled=True)
        self.assertEqual(plan.stored_bytes, HEADER_BYTES + plan.rank * 30)
        self.assertEqual(plan.dense_bytes, 12 * 12 * 6)

    def test_rank_above_mode_dim_padding_path(self):
        # d3=2 < rank needed for a loose-but-real fit: exercises LCG padding.
        t = gaussian(shape=(12, 12, 2), seed=SEED + 2)
        plan = plan_cp(t, 0.50, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.50)
        self.assertTrue(all(math.isfinite(v) for row in plan.c for v in row))


if __name__ == "__main__":
    unittest.main()
