"""Tests for hpsi_tensor_train (stdlib unittest; pytest absent, declared)."""

import math
import random
import unittest

from hpsi.tensor_train import (
    TensorTrainPlan,
    plan_tensor_train,
    reconstruct,
    tensor_train_matvec,
    verify_certificate,
)

RF = (4, 4, 4)
CF = (4, 4, 4)  # 64x64


def planted(ranks, seed=20261218, rf=RF, cf=CF):
    rng = random.Random(seed)
    bonds = (1,) + tuple(ranks) + (1,)
    cores = []
    for t in range(len(rf)):
        n = bonds[t] * rf[t] * cf[t] * bonds[t + 1]
        cores.append(tuple(rng.gauss(0, 1) for _ in range(n)))
    plan = TensorTrainPlan(
        row_factors=rf, col_factors=cf, ranks=tuple(ranks), cores=tuple(cores),
        rows=math.prod(rf), cols=math.prod(cf), target_rel_error=0.0,
        rel_error=0.0, storage_bytes=0, dense_bytes=0, bytes_per_value=2)
    return reconstruct(plan, enabled=True)


def dense_matvec(w, x):
    return [sum(a * b for a, b in zip(row, x)) for row in w]


class TestTensorTrain(unittest.TestCase):
    def test_opt_in_strict_everywhere(self):
        w = planted((2, 2))
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(ValueError):
                plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=bad)
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        with self.assertRaises(ValueError):
            tensor_train_matvec(plan, [0.0] * 64)
        with self.assertRaises(ValueError):
            reconstruct(plan)
        with self.assertRaises(ValueError):
            verify_certificate(plan, w)

    def test_exact_recovery_planted_rank2(self):
        w = planted((2, 2))
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.ranks, (2, 2))
        self.assertLess(plan.rel_error, 1e-9)
        self.assertLess(plan.storage_bytes, plan.dense_bytes)

    def test_exact_recovery_planted_rank3_asymmetric(self):
        rf, cf = (2, 4, 4), (4, 2, 4)  # 32x32
        w = planted((3, 2), seed=7, rf=rf, cf=cf)
        plan = plan_tensor_train(w, rf, cf, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.ranks, (3, 2))
        self.assertLess(plan.rel_error, 1e-9)

    def test_identity_is_rank1(self):
        w = [[1.0 if i == j else 0.0 for j in range(64)] for i in range(64)]
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.ranks, (1, 1))
        self.assertLess(plan.rel_error, 1e-12)

    def test_matvec_matches_dense(self):
        w = planted((2, 3), seed=11)
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        rng = random.Random(3)
        x = [rng.gauss(0, 1) for _ in range(64)]
        y = tensor_train_matvec(plan, x, enabled=True)
        yd = dense_matvec(w, x)
        self.assertLess(max(abs(a - b) for a, b in zip(y, yd)), 1e-8)

    def test_matvec_matches_reconstructed_when_approx(self):
        rng = random.Random(5)
        w = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.9, enabled=True)
        x = [rng.gauss(0, 1) for _ in range(64)]
        y = tensor_train_matvec(plan, x, enabled=True)
        yd = dense_matvec(reconstruct(plan, enabled=True), x)
        self.assertLess(max(abs(a - b) for a, b in zip(y, yd)), 1e-8)

    def test_certificate_recompute_and_refusal(self):
        w = planted((2, 2))
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        err = verify_certificate(plan, w, enabled=True)
        self.assertAlmostEqual(err, plan.rel_error, places=12)
        rng = random.Random(9)
        other = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
        with self.assertRaises(ValueError):
            verify_certificate(plan, other, enabled=True)

    def test_random_matrix_refused_tight_targets(self):
        rng = random.Random(42)
        w = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
        for target in (0.0, 0.01, 0.10):
            with self.assertRaises(ValueError):
                plan_tensor_train(w, RF, CF, target_rel_error=target,
                                  max_rank=16, enabled=True)

    def test_noise_target_met_and_zero_refused(self):
        base = planted((2, 2))
        rng = random.Random(13)
        w = [[v + rng.gauss(0, 0.01) for v in row] for row in base]
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.05, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.05)
        with self.assertRaises(ValueError):
            plan_tensor_train(w, RF, CF, target_rel_error=0.0,
                              max_rank=16, enabled=True)

    def test_max_rank_too_small_refused(self):
        w = planted((3, 3))
        with self.assertRaises(ValueError):
            plan_tensor_train(w, RF, CF, target_rel_error=0.0, max_rank=2,
                              enabled=True)
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, max_rank=3,
                                 enabled=True)
        self.assertEqual(plan.ranks, (3, 3))

    def test_zero_matrix(self):
        w = [[0.0] * 64 for _ in range(64)]
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        self.assertEqual(plan.rel_error, 0.0)
        self.assertEqual(tensor_train_matvec(plan, [1.0] * 64, enabled=True),
                         [0.0] * 64)

    def test_looser_target_uses_no_more_storage(self):
        base = planted((2, 2))
        rng = random.Random(17)
        w = [[v + rng.gauss(0, 0.05) for v in row] for row in base]
        tight = plan_tensor_train(w, RF, CF, target_rel_error=0.10, enabled=True)
        loose = plan_tensor_train(w, RF, CF, target_rel_error=0.50, enabled=True)
        self.assertLessEqual(loose.storage_bytes, tight.storage_bytes)

    def test_invalid_inputs(self):
        w = planted((2, 2))
        bad_calls = [
            lambda: plan_tensor_train(w, (4, 4), CF, target_rel_error=0.0, enabled=True),
            lambda: plan_tensor_train(w, (8, 8, 2), CF, target_rel_error=0.0, enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=1.0, enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=-0.1, enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=float("nan"), enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=0.0, max_rank=0, enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=0.0, max_rank=True, enabled=True),
            lambda: plan_tensor_train(w, RF, CF, target_rel_error=0.0, bytes_per_value=3, enabled=True),
            lambda: plan_tensor_train([[True] * 64] * 64, RF, CF, target_rel_error=0.0, enabled=True),
            lambda: plan_tensor_train([[float("inf")] * 64] * 64, RF, CF, target_rel_error=0.0, enabled=True),
            lambda: plan_tensor_train([[0.0] * 63] * 64, RF, CF, target_rel_error=0.0, enabled=True),
            lambda: plan_tensor_train([[0.0] * 128] * 128, (4, 4, 8), (4, 4, 8),
                                      target_rel_error=0.0, enabled=True),
        ]
        for call in bad_calls:
            with self.assertRaises(ValueError):
                call()

    def test_invalid_x_and_plan(self):
        w = planted((2, 2))
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        with self.assertRaises(ValueError):
            tensor_train_matvec(plan, [0.0] * 63, enabled=True)
        with self.assertRaises(ValueError):
            tensor_train_matvec(plan, [float("nan")] * 64, enabled=True)
        with self.assertRaises(ValueError):
            tensor_train_matvec("not a plan", [0.0] * 64, enabled=True)

    def test_determinism(self):
        w = planted((2, 2))
        a = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        b = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        self.assertEqual(a.ranks, b.ranks)
        self.assertEqual(a.cores, b.cores)
        self.assertEqual(a.rel_error, b.rel_error)

    def test_storage_accounting(self):
        w = planted((2, 2))
        plan = plan_tensor_train(w, RF, CF, target_rel_error=0.0, enabled=True)
        params = 1 * 16 * 2 + 2 * 16 * 2 + 2 * 16 * 1
        self.assertEqual(plan.storage_bytes, params * 2 + 16 + 8 * 3)
        self.assertEqual(plan.dense_bytes, 64 * 64 * 2)


if __name__ == "__main__":
    unittest.main()
