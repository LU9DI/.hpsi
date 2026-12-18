"""Tests for hpsi_block_circulant (stdlib unittest; pytest not required)."""

import math
import random
import unittest

from hpsi.block_circulant import (
    BlockCirculantPlan,
    block_circulant_matvec,
    plan_block_circulant,
    reconstruct,
    verify_certificate,
)

SEED = 20261218


def planted(rows, cols, b, rng):
    gens = [[tuple(rng.gauss(0, 1) for _ in range(b))
             for _ in range(cols // b)] for _ in range(rows // b)]
    w = [[0.0] * cols for _ in range(rows)]
    for bi in range(rows // b):
        for bj in range(cols // b):
            for i in range(b):
                for j in range(b):
                    w[bi * b + i][bj * b + j] = gens[bi][bj][(i - j) % b]
    return w


def dense_matvec(w, x):
    return [sum(row[j] * x[j] for j in range(len(x))) for row in w]


class TestBlockCirculant(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(SEED)

    def test_opt_in_strict_everywhere(self):
        w = planted(8, 8, 4, self.rng)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_block_circulant(w, target_rel_error=0.0, enabled=bad)
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                block_circulant_matvec(plan, [0.0] * 8, enabled=bad)
            with self.assertRaises(ValueError):
                reconstruct(plan, enabled=bad)
            with self.assertRaises(ValueError):
                verify_certificate(plan, w, enabled=bad)

    def test_exact_recovery_planted(self):
        w = planted(64, 64, 8, self.rng)
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.block_size, 8)
        self.assertLess(plan.rel_error, 1e-12)
        self.assertEqual(plan.storage_bytes, 16 + 512 * 2)
        self.assertEqual(plan.dense_bytes, 64 * 64 * 2)

    def test_identity_picks_largest_block(self):
        w = [[1.0 if i == j else 0.0 for j in range(64)] for i in range(64)]
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.block_size, 64)
        self.assertLess(plan.rel_error, 1e-12)

    def test_constant_matrix_exact(self):
        w = [[0.5] * 16 for _ in range(16)]
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.block_size, 16)
        self.assertEqual(plan.rel_error, 0.0)

    def test_zero_matrix(self):
        w = [[0.0] * 8 for _ in range(8)]
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.rel_error, 0.0)
        self.assertEqual(block_circulant_matvec(plan, [1.0] * 8, enabled=True),
                         [0.0] * 8)

    def test_matvec_matches_dense_and_reconstructed(self):
        w = planted(32, 32, 4, self.rng)
        noisy = [[v + self.rng.gauss(0, 0.05) for v in row] for row in w]
        plan = plan_block_circulant(noisy, target_rel_error=0.10, enabled=True)
        x = [self.rng.gauss(0, 1) for _ in range(32)]
        y = block_circulant_matvec(plan, x, enabled=True)
        y_ref = dense_matvec(reconstruct(plan, enabled=True), x)
        self.assertLess(max(abs(a - b) for a, b in zip(y, y_ref)), 1e-9)

    def test_projection_is_optimal_vs_perturbed_generator(self):
        # Any other circulant block must be no closer (projection theorem).
        w = [[self.rng.gauss(0, 1) for _ in range(8)] for _ in range(8)]
        plan = plan_block_circulant(w, target_rel_error=0.99, block_sizes=(8,),
                                    enabled=True)
        approx = reconstruct(plan, enabled=True)
        base = sum((w[i][j] - approx[i][j]) ** 2 for i in range(8) for j in range(8))
        c = list(plan.generators[0][0])
        c[0] += 0.3
        perturbed = [[c[(i - j) % 8] for j in range(8)] for i in range(8)]
        pert = sum((w[i][j] - perturbed[i][j]) ** 2 for i in range(8) for j in range(8))
        self.assertLess(base, pert)

    def test_certificate_recompute_and_mismatch_refused(self):
        w = planted(16, 16, 4, self.rng)
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertAlmostEqual(verify_certificate(plan, w, enabled=True),
                               plan.rel_error, places=12)
        other = [[v + 1.0 for v in row] for row in w]
        with self.assertRaises(ValueError):
            verify_certificate(plan, other, enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(plan, [[0.0] * 4 for _ in range(4)], enabled=True)

    def test_random_gaussian_refused_tight_targets(self):
        w = [[self.rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
        for target in (0.0, 0.10, 0.50):
            with self.assertRaises(ValueError):
                plan_block_circulant(w, target_rel_error=target, enabled=True)

    def test_random_gaussian_loose_target_picks_smallest_block(self):
        w = [[self.rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
        plan = plan_block_circulant(w, target_rel_error=0.80, enabled=True)
        # Expected rel. error sqrt(1 - 1/b): only b=2 (~0.707) meets 0.80.
        self.assertEqual(plan.block_size, 2)
        self.assertAlmostEqual(plan.rel_error, math.sqrt(0.5), delta=0.03)

    def test_noise_target_zero_refused_loose_accepted(self):
        w = planted(64, 64, 8, self.rng)
        noisy = [[v + self.rng.gauss(0, 0.01) for v in row] for row in w]
        with self.assertRaises(ValueError):
            plan_block_circulant(noisy, target_rel_error=0.0, enabled=True)
        plan = plan_block_circulant(noisy, target_rel_error=0.02, enabled=True)
        self.assertEqual(plan.block_size, 8)
        self.assertLess(plan.rel_error, 0.02)

    def test_rectangular_shape(self):
        w = planted(32, 16, 8, self.rng)
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.block_size, 8)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        y = block_circulant_matvec(plan, x, enabled=True)
        y_ref = dense_matvec(w, x)
        self.assertLess(max(abs(a - b) for a, b in zip(y, y_ref)), 1e-9)

    def test_caller_block_sizes_respected(self):
        w = planted(64, 64, 8, self.rng)
        with self.assertRaises(ValueError):
            # b=16 cannot represent the planted b=8 structure exactly.
            plan_block_circulant(w, target_rel_error=0.0, block_sizes=(16,),
                                 enabled=True)
        plan = plan_block_circulant(w, target_rel_error=0.0, block_sizes=(4, 8),
                                    enabled=True)
        self.assertEqual(plan.block_size, 8)

    def test_invalid_inputs(self):
        w = planted(8, 8, 4, self.rng)
        for kwargs in ({"target_rel_error": 1.0}, {"target_rel_error": -0.1},
                       {"target_rel_error": float("nan")},
                       {"target_rel_error": True},
                       {"target_rel_error": 0.0, "bytes_per_value": 3},
                       {"target_rel_error": 0.0, "block_sizes": (3,)},
                       {"target_rel_error": 0.0, "block_sizes": (4, 4)},
                       {"target_rel_error": 0.0, "block_sizes": (1,)},
                       {"target_rel_error": 0.0, "block_sizes": ()}):
            with self.assertRaises(ValueError):
                plan_block_circulant(w, enabled=True, **kwargs)
        for bad_matrix in ([], [[1.0, True]], [[float("inf")]],
                           [[1.0], [1.0, 2.0]], [[0.0] * 65 for _ in range(65)],
                           [[0.0] * 7 for _ in range(5)]):  # gcd(5,7)=1: no tiling
            with self.assertRaises(ValueError):
                plan_block_circulant(bad_matrix, target_rel_error=0.5, enabled=True)

    def test_invalid_x_and_plan(self):
        w = planted(8, 8, 4, self.rng)
        plan = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        for bad_x in ([0.0] * 7, [float("nan")] * 8, [True] * 8, "x"):
            with self.assertRaises(ValueError):
                block_circulant_matvec(plan, bad_x, enabled=True)
        with self.assertRaises(ValueError):
            block_circulant_matvec("not-a-plan", [0.0] * 8, enabled=True)
        broken = BlockCirculantPlan(
            block_size=4, generators=(((0.0,),),), rows=8, cols=8,
            target_rel_error=0.0, rel_error=0.0, storage_bytes=0,
            dense_bytes=128, bytes_per_value=2)
        with self.assertRaises(ValueError):
            block_circulant_matvec(broken, [0.0] * 8, enabled=True)

    def test_determinism_and_storage_accounting(self):
        w = planted(64, 64, 8, self.rng)
        p1 = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        p2 = plan_block_circulant(w, target_rel_error=0.0, enabled=True)
        self.assertEqual(p1, p2)
        values = sum(len(c) for row in p1.generators for c in row)
        self.assertEqual(values, 64 * 64 // 8)
        self.assertEqual(p1.storage_bytes, 16 + values * p1.bytes_per_value)
        self.assertLess(p1.storage_bytes, p1.dense_bytes)


if __name__ == "__main__":
    unittest.main()
