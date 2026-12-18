import math
import random
import unittest

from hpsi.kronecker_factor import (
    KroneckerRefused, kronecker_matvec, plan_kronecker, reconstruct,
    storage_bytes, verify_certificate,
)


def kron(A, B):
    return [[A[i1][j1] * B[i2][j2]
             for j1 in range(len(A[0])) for j2 in range(len(B[0]))]
            for i1 in range(len(A)) for i2 in range(len(B))]


def add(*Ms):
    return [[sum(M[i][j] for M in Ms) for j in range(len(Ms[0][0]))]
            for i in range(len(Ms[0]))]


def rand_mat(rng, r, c, scale=1.0):
    return [[rng.gauss(0, scale) for _ in range(c)] for _ in range(r)]


class TestKronecker(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261218)

    def test_opt_in_strict(self):
        W = kron(rand_mat(self.rng, 2, 2), rand_mat(self.rng, 3, 3))
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(KroneckerRefused):
                plan_kronecker(W, 2, 2, 0.0, enabled=bad)
        plan = plan_kronecker(W, 2, 2, 0.0, enabled=True)
        with self.assertRaises(KroneckerRefused):
            kronecker_matvec(plan, [0.0] * 6)
        with self.assertRaises(KroneckerRefused):
            reconstruct(plan)
        with self.assertRaises(KroneckerRefused):
            verify_certificate(W, plan, 0.1)
        with self.assertRaises(KroneckerRefused):
            storage_bytes(6, 6, 2, 2, 1)

    def test_rank1_exact_recovery(self):
        W = kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
        plan = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        self.assertEqual(len(plan.terms), 1)
        self.assertLess(plan.exact_rel_error, 1e-12)
        approx = reconstruct(plan, enabled=True)
        err = max(abs(W[i][j] - approx[i][j]) for i in range(32) for j in range(32))
        self.assertLess(err, 1e-9)

    def test_rank3_exact_and_storage(self):
        W = add(*[kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
                  for _ in range(3)])
        plan = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        self.assertEqual(len(plan.terms), 3)
        self.assertLess(plan.exact_rel_error, 1e-12)
        # dense 32*32*2=2048; factors 12 + 3*(16+64)*2 = 492
        self.assertEqual((plan.dense_bytes, plan.factorized_bytes), (2048, 492))
        self.assertAlmostEqual(plan.storage_ratio, 492 / 2048)

    def test_identity_is_rank1(self):
        W = [[1.0 if i == j else 0.0 for j in range(16)] for i in range(16)]
        plan = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        self.assertEqual(len(plan.terms), 1)
        self.assertLess(plan.exact_rel_error, 1e-12)

    def test_matvec_matches_dense(self):
        W = add(*[kron(rand_mat(self.rng, 4, 2), rand_mat(self.rng, 4, 8))
                  for _ in range(2)])
        plan = plan_kronecker(W, 4, 2, 0.0, enabled=True)
        x = [self.rng.gauss(0, 1) for _ in range(16)]
        got = kronecker_matvec(plan, x, enabled=True)
        want = [sum(W[i][j] * x[j] for j in range(16)) for i in range(16)]
        self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-9)

    def test_certificate_matches_recomputation(self):
        base = kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
        noise = rand_mat(self.rng, 32, 32, scale=0.01)
        W = add(base, noise)
        plan = plan_kronecker(W, 4, 4, 0.05, enabled=True)
        rel = verify_certificate(W, plan, 0.05, enabled=True)
        self.assertAlmostEqual(rel, plan.exact_rel_error, places=12)
        self.assertLessEqual(rel, 0.05)

    def test_certificate_refuses_mismatched_matrix(self):
        W = kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
        plan = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        other = rand_mat(self.rng, 32, 32)
        with self.assertRaises(KroneckerRefused):
            verify_certificate(other, plan, 0.05, enabled=True)

    def test_max_terms_unreachable_refused(self):
        W = add(*[kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
                  for _ in range(3)])
        with self.assertRaises(KroneckerRefused):
            plan_kronecker(W, 4, 4, 0.0, max_terms=2, enabled=True)
        plan = plan_kronecker(W, 4, 4, 0.0, max_terms=3, enabled=True)
        self.assertEqual(len(plan.terms), 3)

    def test_random_matrix_no_benefit_refused(self):
        # Generic dense matrix: exact/low-error Kronecker sum costs >= dense.
        W = rand_mat(self.rng, 32, 32)
        with self.assertRaises(KroneckerRefused):
            plan_kronecker(W, 4, 4, 0.01, enabled=True)

    def test_zero_matrix(self):
        W = [[0.0] * 8 for _ in range(8)]
        plan = plan_kronecker(W, 2, 2, 0.0, enabled=True)
        self.assertEqual(plan.terms, ())
        self.assertEqual(plan.exact_rel_error, 0.0)
        self.assertEqual(kronecker_matvec(plan, [1.0] * 8, enabled=True), [0.0] * 8)
        self.assertEqual(verify_certificate(W, plan, 0.0, enabled=True), 0.0)

    def test_looser_target_needs_fewer_terms(self):
        # Planted spectrum: one dominant term + small terms.
        big = kron(rand_mat(self.rng, 4, 4, 3.0), rand_mat(self.rng, 8, 8, 3.0))
        small = [kron(rand_mat(self.rng, 4, 4, 0.1), rand_mat(self.rng, 8, 8, 0.1))
                 for _ in range(4)]
        W = add(big, *small)
        tight = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        loose = plan_kronecker(W, 4, 4, 0.05, enabled=True)
        self.assertEqual(len(tight.terms), 5)
        self.assertEqual(len(loose.terms), 1)
        self.assertLessEqual(loose.exact_rel_error, 0.05)

    def test_invalid_inputs(self):
        W = rand_mat(self.rng, 8, 8)
        cases = [
            lambda: plan_kronecker(W, 3, 2, 0.1, enabled=True),      # 3 does not divide 8
            lambda: plan_kronecker(W, 1, 2, 0.1, enabled=True),      # m1 < 2
            lambda: plan_kronecker(W, 8, 2, 0.1, enabled=True),      # m2 = 1
            lambda: plan_kronecker(W, 2, 2, 1.0, enabled=True),      # target = 1
            lambda: plan_kronecker(W, 2, 2, -0.1, enabled=True),
            lambda: plan_kronecker(W, 2, 2, float("nan"), enabled=True),
            lambda: plan_kronecker([[1.0, True], [0.0, 1.0]], 2, 2, 0.0, enabled=True),
            lambda: plan_kronecker([[1.0, float("inf")], [0.0, 1.0]], 2, 2, 0.0, enabled=True),
            lambda: plan_kronecker([[1.0, 2.0], [3.0]], 2, 2, 0.0, enabled=True),  # ragged
            lambda: plan_kronecker([], 2, 2, 0.0, enabled=True),
            lambda: plan_kronecker(W, 2, 2, 0.1, max_terms=-1, enabled=True),
            lambda: plan_kronecker(W, 2, 2, 0.1, float_bytes=3, enabled=True),
            lambda: plan_kronecker(rand_mat(self.rng, 65, 2), 5, 2, 0.1, enabled=True),  # cap
        ]
        for fn in cases:
            with self.assertRaises(KroneckerRefused):
                fn()

    def test_matvec_invalid_x(self):
        W = kron(rand_mat(self.rng, 2, 2), rand_mat(self.rng, 2, 2))
        plan = plan_kronecker(W, 2, 2, 0.0, enabled=True)
        for bad_x in ([0.0] * 3, [0.0, True, 0.0, 0.0], [float("nan")] * 4):
            with self.assertRaises(KroneckerRefused):
                kronecker_matvec(plan, bad_x, enabled=True)

    def test_determinism(self):
        W = add(*[kron(rand_mat(self.rng, 4, 4), rand_mat(self.rng, 8, 8))
                  for _ in range(2)])
        p1 = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        p2 = plan_kronecker(W, 4, 4, 0.0, enabled=True)
        self.assertEqual(p1.terms, p2.terms)
        self.assertEqual(p1.singular_values, p2.singular_values)

    def test_singular_values_descending_and_energy(self):
        W = rand_mat(self.rng, 16, 16)
        plan = plan_kronecker(W, 4, 4, 0.5, enabled=True)
        sv = plan.singular_values
        self.assertTrue(all(sv[i] >= sv[i + 1] for i in range(len(sv) - 1)))
        energy = sum(v * v for row in W for v in row)
        self.assertAlmostEqual(sum(s * s for s in sv), energy, places=6)


if __name__ == "__main__":
    unittest.main()
