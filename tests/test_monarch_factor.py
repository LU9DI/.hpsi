"""Tests for hpsi_monarch_factor (stdlib unittest, synthetic only)."""

import math
import random
import unittest
from dataclasses import replace

from hpsi.monarch_factor import (
    HEADER_BYTES,
    monarch_matvec,
    plan_monarch,
    reconstruct,
    verify_certificate,
)

SEED = 20261218


def planted(rng, p, q, s, t):
    left = [[[rng.gauss(0, 1) for _ in range(s)] for _ in range(p)]
            for _ in range(q)]
    right = [[[rng.gauss(0, 1) for _ in range(t)] for _ in range(q)]
             for _ in range(s)]
    w = [[0.0] * (s * t) for _ in range(p * q)]
    for r1 in range(p):
        for r2 in range(q):
            for j1 in range(s):
                for j2 in range(t):
                    w[r1 * q + r2][j1 * t + j2] = left[r2][r1][j1] * right[j1][r2][j2]
    return w


def dense_matvec(w, x):
    return [sum(row[j] * x[j] for j in range(len(x))) for row in w]


class MonarchFactorTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(SEED)

    def test_opt_in_strict_everywhere(self):
        w = planted(self.rng, 4, 4, 4, 4)
        plan = plan_monarch(w, 0.0, enabled=True)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_monarch(w, 0.0, enabled=bad)
            with self.assertRaises(ValueError):
                monarch_matvec(plan, [0.0] * 16, enabled=bad)
            with self.assertRaises(ValueError):
                reconstruct(plan, enabled=bad)
            with self.assertRaises(ValueError):
                verify_certificate(plan, w, enabled=bad)
        with self.assertRaises(ValueError):
            plan_monarch(w, 0.0)  # default is off

    def test_planted_square_recovered_exactly(self):
        w = planted(self.rng, 8, 8, 8, 8)  # 64x64
        plan = plan_monarch(w, 0.0, enabled=True)
        self.assertEqual((plan.p, plan.q, plan.s, plan.t), (8, 8, 8, 8))
        self.assertLess(plan.rel_error, 1e-12)
        self.assertEqual(plan.stored_values, 2 * 8 ** 3)
        self.assertEqual(plan.storage_bytes, HEADER_BYTES + 1024 * 2)
        self.assertEqual(plan.dense_bytes, 64 * 64 * 2)
        self.assertLess(plan.storage_bytes, plan.dense_bytes)

    def test_planted_rectangular_recovered(self):
        w = planted(self.rng, 4, 8, 4, 4)  # 32x16
        plan = plan_monarch(w, 0.0, enabled=True)
        self.assertEqual((plan.p, plan.q, plan.s, plan.t), (4, 8, 4, 4))
        self.assertLess(plan.rel_error, 1e-12)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        y = monarch_matvec(plan, x, enabled=True)
        for got, want in zip(y, dense_matvec(w, x)):
            self.assertAlmostEqual(got, want, places=9)

    def test_matvec_matches_reconstructed_dense(self):
        w = [[self.rng.gauss(0, 1) for _ in range(16)] for _ in range(16)]
        plan = plan_monarch(w, 0.95, enabled=True)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        y = monarch_matvec(plan, x, enabled=True)
        for got, want in zip(y, dense_matvec(reconstruct(plan, enabled=True), x)):
            self.assertAlmostEqual(got, want, places=9)

    def test_zero_matrix(self):
        w = [[0.0] * 16 for _ in range(16)]
        plan = plan_monarch(w, 0.0, enabled=True)
        self.assertEqual(plan.rel_error, 0.0)
        self.assertEqual(monarch_matvec(plan, [1.0] * 16, enabled=True),
                         tuple([0.0] * 16))

    def test_exact_but_not_smaller_is_refused(self):
        # Geometry (2,16,8,2): stored values == dense values, header
        # makes it strictly larger; exactness does not rescue it.
        w = planted(self.rng, 2, 16, 8, 2)  # 32x16
        with self.assertRaises(ValueError) as ctx:
            plan_monarch(w, 0.0, enabled=True, geometries=[(2, 8)])
        self.assertIn("best candidate", str(ctx.exception))

    def test_random_gaussian_refused_at_tight_targets(self):
        w = [[self.rng.gauss(0, 1) for _ in range(32)] for _ in range(32)]
        for target in (0.0, 0.1):
            with self.assertRaises(ValueError):
                plan_monarch(w, target, enabled=True)

    def test_random_gaussian_loose_target_reports_exact_error(self):
        w = [[self.rng.gauss(0, 1) for _ in range(32)] for _ in range(32)]
        plan = plan_monarch(w, 0.9, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.9)
        self.assertLess(plan.storage_bytes, plan.dense_bytes)
        self.assertAlmostEqual(verify_certificate(plan, w, enabled=True),
                               plan.rel_error, places=12)

    def test_noise_kills_zero_target_but_declared_target_works(self):
        w = planted(self.rng, 4, 4, 4, 4)
        noisy = [[v + self.rng.gauss(0, 0.01) for v in row] for row in w]
        with self.assertRaises(ValueError):
            plan_monarch(noisy, 0.0, enabled=True)
        plan = plan_monarch(noisy, 0.05, enabled=True)
        self.assertGreater(plan.rel_error, 0.0)
        self.assertLessEqual(plan.rel_error, 0.05)

    def test_slice_fit_is_optimal_vs_perturbed_factor(self):
        # Perturbing one fitted factor entry must not improve the error:
        # per-slice rank-1 is the Frobenius optimum for the geometry.
        w = [[self.rng.gauss(0, 1) for _ in range(16)] for _ in range(16)]
        plan = plan_monarch(w, 0.99, enabled=True, geometries=[(4, 4)])
        base = verify_certificate(plan, w, enabled=True)
        left = [[list(row) for row in block] for block in plan.left]
        left[0][0][0] += 0.05
        perturbed = replace(
            plan,
            left=tuple(tuple(tuple(r) for r in b) for b in left),
            rel_error=0.0)
        approx = reconstruct(perturbed, enabled=True)
        num = sum((w[i][j] - approx[i][j]) ** 2
                  for i in range(16) for j in range(16))
        den = sum(v * v for row in w for v in row)
        self.assertGreater(math.sqrt(num / den), base)

    def test_certificate_refuses_divergent_matrix_and_shape(self):
        w = planted(self.rng, 4, 4, 4, 4)
        plan = plan_monarch(w, 0.0, enabled=True)
        other = [[v + 0.1 for v in row] for row in w]
        with self.assertRaises(ValueError):
            verify_certificate(plan, other, enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(plan, w[:8], enabled=True)
        tampered = replace(plan, rel_error=0.5)
        with self.assertRaises(ValueError):
            verify_certificate(tampered, w, enabled=True)

    def test_caller_geometries_respected(self):
        w = planted(self.rng, 4, 4, 4, 4)  # 16x16, geometry (4,4)
        with self.assertRaises(ValueError):
            plan_monarch(w, 0.0, enabled=True, geometries=[(2, 2)])
        plan = plan_monarch(w, 0.0, enabled=True, geometries=[(4, 4)])
        self.assertEqual((plan.p, plan.s), (4, 4))

    def test_invalid_inputs_refused(self):
        w = planted(self.rng, 4, 4, 4, 4)
        for target in (-0.1, 1.0, float("nan"), True, "0"):
            with self.assertRaises(ValueError):
                plan_monarch(w, target, enabled=True)
        for bpv in (0, 3, True, "2"):
            with self.assertRaises(ValueError):
                plan_monarch(w, 0.0, enabled=True, bytes_per_value=bpv)
        for geom in ([], [(3, 4)], [(4, 3)], [(1, 4)], [(16, 4)],
                     [(4, 4), (4, 4)], [(4,)], [("4", 4)]):
            with self.assertRaises(ValueError):
                plan_monarch(w, 0.0, enabled=True, geometries=geom)
        for bad in ([], [[1.0], [1.0, 2.0]], [[True] * 4] * 4,
                    [[float("inf")] * 4] * 4, [[float("nan")] * 4] * 4,
                    [[0.0] * 65], [[0.0] * 4] * 65):
            with self.assertRaises(ValueError):
                plan_monarch(bad, 0.0, enabled=True)

    def test_prime_shape_has_no_geometry(self):
        w = [[self.rng.gauss(0, 1) for _ in range(7)] for _ in range(5)]
        with self.assertRaises(ValueError):
            plan_monarch(w, 0.99, enabled=True)

    def test_invalid_x_and_plan_refused(self):
        w = planted(self.rng, 4, 4, 4, 4)
        plan = plan_monarch(w, 0.0, enabled=True)
        for x in ([0.0] * 15, [float("nan")] * 16, [True] * 16, "x"):
            with self.assertRaises(ValueError):
                monarch_matvec(plan, x, enabled=True)
        with self.assertRaises(ValueError):
            monarch_matvec("not-a-plan", [0.0] * 16, enabled=True)
        broken = replace(plan, left=plan.left[:1])
        with self.assertRaises(ValueError):
            monarch_matvec(broken, [0.0] * 16, enabled=True)

    def test_determinism_and_storage_accounting(self):
        w = [[self.rng.gauss(0, 1) for _ in range(16)] for _ in range(16)]
        a = plan_monarch(w, 0.9, enabled=True, bytes_per_value=4)
        b = plan_monarch(w, 0.9, enabled=True, bytes_per_value=4)
        self.assertEqual(a, b)
        self.assertEqual(a.storage_bytes, HEADER_BYTES + a.stored_values * 4)
        self.assertEqual(a.dense_bytes, 16 * 16 * 4)
        self.assertEqual(a.stored_values,
                         a.q * a.p * a.s + a.s * a.q * a.t)


if __name__ == "__main__":
    unittest.main()
