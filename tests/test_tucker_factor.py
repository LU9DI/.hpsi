import math
import random
import unittest
from dataclasses import replace

from hpsi.tucker_factor import (
    HEADER_BYTES,
    TuckerRefused,
    plan_tucker,
    reconstruct,
    slice_matvec,
    verify_certificate,
)


def orthonormal_columns(rng, d, r):
    cols = []
    for _ in range(r):
        v = [rng.gauss(0, 1) for _ in range(d)]
        for c in cols:
            dot = sum(a * b for a, b in zip(v, c))
            v = [a - dot * b for a, b in zip(v, c)]
        n = math.sqrt(sum(a * a for a in v))
        cols.append([a / n for a in v])
    return cols


def planted(rng, shape, ranks, scale=1.0):
    d1, d2, d3 = shape
    r1, r2, r3 = ranks
    u1 = orthonormal_columns(rng, d1, r1)
    u2 = orthonormal_columns(rng, d2, r2)
    u3 = orthonormal_columns(rng, d3, r3)
    core = [[[rng.gauss(0, scale) for _ in range(r3)] for _ in range(r2)]
            for _ in range(r1)]
    tensor = [[[sum(core[a][b][c] * u1[a][i] * u2[b][j] * u3[c][k]
                     for a in range(r1) for b in range(r2) for c in range(r3))
                for k in range(d3)] for j in range(d2)] for i in range(d1)]
    return tensor


def gaussian(rng, shape):
    d1, d2, d3 = shape
    return [[[rng.gauss(0, 1) for _ in range(d3)] for _ in range(d2)]
            for _ in range(d1)]


class TuckerFactorTest(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261218)
        self.tensor = planted(self.rng, (16, 16, 8), (6, 6, 4))

    def test_opt_in_strict_everywhere(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_tucker(self.tensor, 0.0, enabled=bad)
            with self.assertRaises(ValueError):
                slice_matvec(plan, 0, [0.0] * 16, enabled=bad)
            with self.assertRaises(ValueError):
                reconstruct(plan, enabled=bad)
            with self.assertRaises(ValueError):
                verify_certificate(self.tensor, plan, enabled=bad)
        with self.assertRaises(ValueError):  # default is off
            plan_tucker(self.tensor, 0.0)

    def test_exact_recovery_planted(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        self.assertLess(plan.rel_error, 1e-12)
        self.assertLessEqual(plan.ranks[0], 6)
        self.assertLessEqual(plan.ranks[1], 6)
        self.assertLessEqual(plan.ranks[2], 4)
        self.assertLess(plan.stored_bytes, plan.dense_bytes)
        recon = reconstruct(plan, enabled=True)
        worst = max(abs(recon[i][j][k] - self.tensor[i][j][k])
                    for i in range(16) for j in range(16) for k in range(8))
        self.assertLess(worst, 1e-9)

    def test_storage_accounting_exact(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        r1, r2, r3 = plan.ranks
        values = r1 * r2 * r3 + 16 * r1 + 16 * r2 + 8 * r3
        self.assertEqual(plan.stored_bytes, HEADER_BYTES + values * 2)
        self.assertEqual(plan.dense_bytes, 16 * 16 * 8 * 2)

    def test_slice_matvec_matches_dense_slice(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        for k in range(8):
            got = slice_matvec(plan, k, x, enabled=True)
            want = [sum(self.tensor[i][j][k] * x[j] for j in range(16))
                    for i in range(16)]
            self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-9)

    def test_slice_matvec_matches_reconstructed_when_lossy(self):
        noisy = [[[v + self.rng.gauss(0, 0.05) for v in row] for row in plane]
                 for plane in self.tensor]
        plan = plan_tucker(noisy, 0.2, enabled=True)
        recon = reconstruct(plan, enabled=True)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        got = slice_matvec(plan, 3, x, enabled=True)
        want = [sum(recon[i][j][3] * x[j] for j in range(16)) for i in range(16)]
        self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-9)

    def test_zero_tensor_cheapest_ranks(self):
        zero = [[[0.0] * 8 for _ in range(16)] for _ in range(16)]
        plan = plan_tucker(zero, 0.0, enabled=True)
        self.assertEqual(plan.ranks, (1, 1, 1))
        self.assertEqual(plan.rel_error, 0.0)

    def test_gaussian_refused_at_tight_target(self):
        g = gaussian(self.rng, (16, 16, 8))
        with self.assertRaises(TuckerRefused):
            plan_tucker(g, 0.0, enabled=True)
        with self.assertRaises(TuckerRefused):
            plan_tucker(g, 0.1, enabled=True)

    def test_gaussian_accepted_at_loose_target_with_exact_error(self):
        g = gaussian(self.rng, (16, 16, 8))
        plan = plan_tucker(g, 0.9, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.9)
        self.assertAlmostEqual(verify_certificate(g, plan, enabled=True),
                               plan.rel_error, places=12)

    def test_noise_kills_zero_target_but_declared_target_works(self):
        noisy = [[[v + self.rng.gauss(0, 0.01) for v in row] for row in plane]
                 for plane in self.tensor]
        with self.assertRaises(TuckerRefused):
            plan_tucker(noisy, 0.0, enabled=True)
        plan = plan_tucker(noisy, 0.1, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.1)
        self.assertGreater(plan.rel_error, 0.0)

    def test_exact_but_not_smaller_refused(self):
        # 2x2x2: cheapest stored = 16 + (1+2+2+2)*2 = 30 B >= dense 16 B.
        small = planted(self.rng, (2, 2, 2), (1, 1, 1))
        with self.assertRaises(TuckerRefused):
            plan_tucker(small, 0.0, enabled=True)

    def test_certificate_refuses_tampered_plan_and_wrong_tensor(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(self.tensor, replace(plan, rel_error=0.5),
                               enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(self.tensor,
                               replace(plan, stored_bytes=plan.stored_bytes + 2),
                               enabled=True)
        other = gaussian(self.rng, (16, 16, 8))
        with self.assertRaises(ValueError):
            verify_certificate(other, plan, enabled=True)
        with self.assertRaises(ValueError):
            verify_certificate(gaussian(self.rng, (8, 8, 8)), plan, enabled=True)

    def test_invalid_inputs_refused(self):
        for bad_target in (-0.1, 1.0, float("nan"), float("inf"), True, "0"):
            with self.assertRaises(ValueError):
                plan_tucker(self.tensor, bad_target, enabled=True)
        for bad_bpv in (0, 3, True, 2.0):
            with self.assertRaises(ValueError):
                plan_tucker(self.tensor, 0.0, bytes_per_value=bad_bpv, enabled=True)
        ragged = [[[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0, 4.0]]]
        with self.assertRaises(ValueError):
            plan_tucker(ragged, 0.0, enabled=True)
        for bad_value in (float("nan"), float("inf"), True, "x"):
            t = [[[bad_value] * 4 for _ in range(4)] for _ in range(4)]
            with self.assertRaises(ValueError):
                plan_tucker(t, 0.0, enabled=True)
        with self.assertRaises(ValueError):  # 2-D, not 3-D
            plan_tucker([[1.0, 2.0], [3.0, 4.0]], 0.0, enabled=True)
        with self.assertRaises(ValueError):  # dim over cap
            plan_tucker([[[0.0] * 2 for _ in range(2)] for _ in range(33)],
                        0.0, enabled=True)

    def test_slice_matvec_invalid_args(self):
        plan = plan_tucker(self.tensor, 0.0, enabled=True)
        for bad_k in (-1, 8, True, 1.5):
            with self.assertRaises(ValueError):
                slice_matvec(plan, bad_k, [0.0] * 16, enabled=True)
        for bad_x in ([0.0] * 15, [float("nan")] * 16, [True] * 16):
            with self.assertRaises(ValueError):
                slice_matvec(plan, 0, bad_x, enabled=True)
        with self.assertRaises(ValueError):
            slice_matvec("not-a-plan", 0, [0.0] * 16, enabled=True)

    def test_determinism(self):
        a = plan_tucker(self.tensor, 0.0, enabled=True)
        b = plan_tucker(self.tensor, 0.0, enabled=True)
        self.assertEqual(a, b)

    def test_cheaper_target_never_costs_more(self):
        noisy = [[[v + self.rng.gauss(0, 0.05) for v in row] for row in plane]
                 for plane in self.tensor]
        tight = plan_tucker(noisy, 0.1, enabled=True)
        loose = plan_tucker(noisy, 0.3, enabled=True)
        self.assertLessEqual(loose.stored_bytes, tight.stored_bytes)
        self.assertLessEqual(tight.rel_error, 0.1)
        self.assertLessEqual(loose.rel_error, 0.3)

    def test_bytes_per_value_scales_accounting(self):
        plan = plan_tucker(self.tensor, 0.0, bytes_per_value=1, enabled=True)
        self.assertEqual(plan.dense_bytes, 16 * 16 * 8)
        self.assertEqual(verify_certificate(self.tensor, plan, enabled=True),
                         plan.rel_error)


if __name__ == "__main__":
    unittest.main()
