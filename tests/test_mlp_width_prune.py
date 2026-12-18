"""Local tests for hpsi_mlp_width_prune (stdlib unittest, synthetic only)."""

import math
import random
import unittest

from hpsi.mlp_width_prune import (
    MlpWidthPruneError,
    assert_eval_error,
    mlp_output,
    plan_mlp_width_prune,
    sliced_matrices,
    storage_bytes,
)


def planted_block(hidden=16, intermediate=64, seed=7, decay=8.0, floor=0.0):
    """Synthetic SwiGLU block whose neuron strengths decay geometrically."""
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(hidden)
    gate = [[rng.gauss(0, scale) for _ in range(hidden)] for _ in range(intermediate)]
    up = [[rng.gauss(0, scale) for _ in range(hidden)] for _ in range(intermediate)]
    strength = [math.exp(-j / decay) + floor for j in range(intermediate)]
    # Shuffle strengths so the ranking cannot cheat on index order.
    order = list(range(intermediate))
    rng.shuffle(order)
    shuffled = [0.0] * intermediate
    for pos, j in enumerate(order):
        shuffled[j] = strength[pos]
    down = [
        [rng.gauss(0, scale) * shuffled[j] for j in range(intermediate)]
        for _ in range(hidden)
    ]
    acts = [[rng.gauss(0, 1) for _ in range(hidden)] for _ in range(128)]
    return gate, up, down, acts


class TestMlpWidthPrune(unittest.TestCase):
    def test_opt_in_strict_default_off(self):
        gate, up, down, acts = planted_block()
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05)
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, enabled=1)
        with self.assertRaises(MlpWidthPruneError):
            mlp_output(gate, up, down, acts)
        with self.assertRaises(MlpWidthPruneError):
            storage_bytes(16, 64, 10)

    def test_plan_meets_target_and_is_minimal_prefix(self):
        gate, up, down, acts = planted_block()
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, enabled=True)
        self.assertLessEqual(plan.calibration_rel_frobenius_error, 0.05)
        self.assertLess(plan.keep_count, plan.intermediate)
        self.assertEqual(tuple(sorted(plan.keep)), plan.keep)
        self.assertEqual(sorted(plan.ranking), list(range(plan.intermediate)))
        self.assertEqual(set(plan.keep), set(plan.ranking[: plan.keep_count]))
        # Minimality: dropping the least important kept neuron breaks target.
        if plan.keep_count > 0:
            smaller = plan.ranking[: plan.keep_count - 1]
            full = mlp_output(gate, up, down, acts, enabled=True)
            approx = mlp_output(gate, up, down, acts, keep=smaller, enabled=True)
            num = sum((a - b) ** 2 for rf, ra in zip(full, approx) for a, b in zip(rf, ra))
            den = sum(a * a for rf in full for a in rf)
            self.assertGreater(math.sqrt(num / den), 0.05)

    def test_certificate_matches_recomputation(self):
        gate, up, down, acts = planted_block()
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.02, enabled=True)
        full = mlp_output(gate, up, down, acts, enabled=True)
        approx = mlp_output(gate, up, down, acts, keep=plan.keep, enabled=True)
        num = sum((a - b) ** 2 for rf, ra in zip(full, approx) for a, b in zip(rf, ra))
        den = sum(a * a for rf in full for a in rf)
        self.assertAlmostEqual(
            math.sqrt(num / den), plan.calibration_rel_frobenius_error, places=12
        )
        self.assertGreaterEqual(
            plan.calibration_max_token_rel_error, plan.calibration_rel_frobenius_error
        )

    def test_sliced_matrices_reproduce_kept_output(self):
        gate, up, down, acts = planted_block()
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, enabled=True)
        g_s, u_s, d_s = sliced_matrices(plan, gate, up, down, enabled=True)
        self.assertEqual(len(g_s), plan.keep_count)
        self.assertEqual(len(u_s), plan.keep_count)
        self.assertEqual(len(d_s), plan.hidden)
        self.assertTrue(all(len(r) == plan.keep_count for r in d_s))
        via_slice = mlp_output(g_s, u_s, d_s, acts, enabled=True)
        via_keep = mlp_output(gate, up, down, acts, keep=plan.keep, enabled=True)
        for rs, rk in zip(via_slice, via_keep):
            for a, b in zip(rs, rk):
                self.assertAlmostEqual(a, b, places=12)

    def test_max_keep_unreachable_refused(self):
        gate, up, down, acts = planted_block()
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.01, enabled=True)
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(
                gate, up, down, acts,
                max_rel_error=0.01, max_keep=max(0, plan.keep_count - 1), enabled=True,
            )
        ok = plan_mlp_width_prune(
            gate, up, down, acts,
            max_rel_error=0.01, max_keep=plan.keep_count, enabled=True,
        )
        self.assertEqual(ok.keep, plan.keep)

    def test_uniform_strength_needs_almost_everything(self):
        # Negative: no planted structure -> a tight target keeps ~all neurons.
        gate, up, down, acts = planted_block(decay=1e9, floor=0.0)
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, enabled=True)
        self.assertGreater(plan.keep_fraction, 0.8)

    def test_shift_guard_refuses_and_same_distribution_passes(self):
        # Hand-built block: neuron 0 dominates calibration, neuron 1 is
        # silent there but is the only one awake on shifted eval data.
        gate = [[1.0, 0.0], [0.0, 1.0]]
        up = [[1.0, 0.0], [0.0, 1.0]]
        down = [[1.0, 0.0], [0.0, 1.0]]
        calib = [[2.0, 0.0], [3.0, 0.0], [1.0, 0.0]]
        plan = plan_mlp_width_prune(gate, up, down, calib, max_rel_error=0.01, enabled=True)
        self.assertEqual(plan.keep, (0,))
        self.assertEqual(plan.calibration_rel_frobenius_error, 0.0)
        err = assert_eval_error(
            plan, gate, up, down, [[2.0, 0.0]], max_rel_error=0.01, enabled=True
        )
        self.assertEqual(err, 0.0)
        with self.assertRaises(MlpWidthPruneError):
            assert_eval_error(
                plan, gate, up, down, [[0.0, 2.0]], max_rel_error=0.5, enabled=True
            )

    def test_zero_target_keeps_everything_needed_exactly(self):
        gate, up, down, acts = planted_block()
        plan = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.0, enabled=True)
        self.assertLessEqual(plan.calibration_rel_frobenius_error, 1e-12)

    def test_zero_calibration_output_refused(self):
        gate, up, down, _ = planted_block()
        zeros = [[0.0] * 16 for _ in range(4)]
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(gate, up, down, zeros, max_rel_error=0.05, enabled=True)

    def test_storage_accounting_charges_indices(self):
        acc = storage_bytes(1024, 4096, 1024, bytes_per_param=2, layers=24, enabled=True)
        self.assertEqual(acc.dense_bytes, 24 * 3 * 1024 * 4096 * 2)
        self.assertEqual(acc.index_bytes_total, 24 * 1024 * 4)
        self.assertEqual(
            acc.pruned_bytes, 24 * 3 * 1024 * 1024 * 2 + acc.index_bytes_total
        )
        self.assertGreater(acc.ratio, 0.25)  # indices make it worse than naive 1/4
        self.assertLess(acc.ratio, 0.26)
        full = storage_bytes(1024, 4096, 4096, enabled=True)
        self.assertGreater(full.ratio, 1.0)  # keeping all + indices costs extra

    def test_invalid_inputs_refused(self):
        gate, up, down, acts = planted_block()
        bad_calls = [
            lambda: plan_mlp_width_prune(gate, up, down, acts, max_rel_error=1.0, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, down, acts, max_rel_error=-0.1, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, down, acts, max_rel_error=True, enabled=True),
            lambda: plan_mlp_width_prune(gate[:-1], up, down, acts, max_rel_error=0.05, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, [r[:-1] for r in down], acts, max_rel_error=0.05, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, down, [r[:-1] for r in acts], max_rel_error=0.05, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, max_keep=True, enabled=True),
            lambda: plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, max_keep=10**6, enabled=True),
            lambda: mlp_output(gate, up, down, acts, keep=(0, 0), enabled=True),
            lambda: mlp_output(gate, up, down, acts, keep=(64,), enabled=True),
            lambda: storage_bytes(1024, 4096, 4097, enabled=True),
            lambda: storage_bytes(True, 4096, 10, enabled=True),
        ]
        for call in bad_calls:
            with self.assertRaises(MlpWidthPruneError):
                call()
        nan_gate = [row[:] for row in gate]
        nan_gate[0][0] = float("nan")
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(nan_gate, up, down, acts, max_rel_error=0.05, enabled=True)
        bool_gate = [row[:] for row in gate]
        bool_gate[0][0] = True
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(bool_gate, up, down, acts, max_rel_error=0.05, enabled=True)
        ragged = [row[:] for row in acts]
        ragged[0] = ragged[0][:-1]
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(gate, up, down, ragged, max_rel_error=0.05, enabled=True)

    def test_work_budget_cap_refused(self):
        hidden, intermediate, tokens = 128, 512, 1024  # product >> MAX_WORK
        gate = [[0.0] * hidden for _ in range(intermediate)]
        up = [[0.0] * hidden for _ in range(intermediate)]
        down = [[0.0] * intermediate for _ in range(hidden)]
        acts = [[0.0] * hidden for _ in range(tokens)]
        with self.assertRaises(MlpWidthPruneError):
            plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.05, enabled=True)

    def test_determinism(self):
        gate, up, down, acts = planted_block()
        a = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.03, enabled=True)
        b = plan_mlp_width_prune(gate, up, down, acts, max_rel_error=0.03, enabled=True)
        self.assertEqual(a, b)

    def test_silu_known_values_via_output(self):
        # hidden=intermediate=1, gate=up=down=1: y = silu(x) * x.
        out = mlp_output([[1.0]], [[1.0]], [[1.0]], [[0.0], [1.0], [-1.0]], enabled=True)
        self.assertEqual(out[0][0], 0.0)
        self.assertAlmostEqual(out[1][0], 1.0 / (1.0 + math.exp(-1.0)), places=15)
        self.assertAlmostEqual(out[2][0], 1.0 / (1.0 + math.exp(1.0)), places=15)


if __name__ == "__main__":
    unittest.main()
