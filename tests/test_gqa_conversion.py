"""Tests for hpsi_gqa_conversion (unittest; pytest not required)."""

import math
import random
import unittest

from hpsi.gqa_conversion import (
    GqaConversionError,
    assert_eval_error,
    attention_outputs,
    exact_rel_error,
    grouped_attention_outputs,
    kv_storage_bytes,
    merged_keys_values,
    plan_gqa_conversion,
)


def planted(seed=20261218, heads=8, protos=2, seq=24, q=8, d=8, noise=0.05):
    rng = random.Random(seed)
    pk = [[[rng.gauss(0, 1) for _ in range(d)] for _ in range(seq)] for _ in range(protos)]
    pv = [[[rng.gauss(0, 1) for _ in range(d)] for _ in range(seq)] for _ in range(protos)]
    queries, keys, values = [], [], []
    for h in range(heads):
        p = h % protos
        keys.append([[x + rng.gauss(0, noise) for x in row] for row in pk[p]])
        values.append([[x + rng.gauss(0, noise) for x in row] for row in pv[p]])
        queries.append([[rng.gauss(0, 1) for _ in range(d)] for _ in range(q)])
    return queries, keys, values


class TestGqaConversion(unittest.TestCase):
    def test_opt_in_strict_default_off(self):
        q, k, v = planted()
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(GqaConversionError):
                plan_gqa_conversion(q, k, v, 0.1, enabled=bad)
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, v, 0.1)  # default off

    def test_planted_groups_recovered_within_target(self):
        q, k, v = planted(noise=0.02)
        plan = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        self.assertLessEqual(plan.rel_error, 0.10)
        self.assertEqual(plan.groups, ((0, 2, 4, 6), (1, 3, 5, 7)))

    def test_certificate_matches_independent_recomputation(self):
        q, k, v = planted(noise=0.05)
        plan = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        rel, max_abs = exact_rel_error(q, k, v, plan.groups, enabled=True)
        self.assertAlmostEqual(rel, plan.rel_error, places=12)
        self.assertAlmostEqual(max_abs, plan.max_abs_deviation, places=12)
        # Manual Frobenius recomputation from raw outputs.
        full = attention_outputs(q, k, v, enabled=True)
        grouped = grouped_attention_outputs(q, k, v, plan.groups, enabled=True)
        sse = sum(
            (b - a) ** 2
            for hf, hg in zip(full, grouped)
            for rf, rg in zip(hf, hg)
            for a, b in zip(rf, rg)
        )
        norm = sum(a * a for hf in full for rf in hf for a in rf)
        self.assertAlmostEqual(math.sqrt(sse / norm), plan.rel_error, places=12)

    def test_merged_kv_is_exact_mean(self):
        keys = [[[1.0, 3.0]], [[3.0, 5.0]], [[10.0, -2.0]]]
        values = [[[2.0]], [[4.0]], [[9.0]]]
        gk, gv = merged_keys_values(keys, values, [(0, 1), (2,)], enabled=True)
        self.assertEqual(gk, [[[2.0, 4.0]], [[10.0, -2.0]]])
        self.assertEqual(gv, [[[3.0]], [[9.0]]])

    def test_identity_grouping_is_exact(self):
        q, k, v = planted()
        rel, max_abs = exact_rel_error(
            q, k, v, [(h,) for h in range(8)], enabled=True
        )
        self.assertEqual((rel, max_abs), (0.0, 0.0))

    def test_identical_dyadic_heads_merge_at_zero_target(self):
        # Integer-valued K/V: mean pooling is exact in binary floating point.
        rng = random.Random(3)
        base_k = [[float(rng.randint(-4, 4)) for _ in range(4)] for _ in range(6)]
        base_v = [[float(rng.randint(-4, 4)) for _ in range(4)] for _ in range(6)]
        keys = [[row[:] for row in base_k] for _ in range(4)]
        values = [[row[:] for row in base_v] for _ in range(4)]
        queries = [
            [[rng.gauss(0, 1) for _ in range(4)] for _ in range(3)] for _ in range(4)
        ]
        plan = plan_gqa_conversion(queries, keys, values, 0.0, enabled=True)
        self.assertEqual(plan.group_count, 1)
        self.assertEqual(plan.rel_error, 0.0)

    def test_independent_heads_do_not_merge(self):
        q, k, v = planted(protos=8, noise=0.0)
        plan = plan_gqa_conversion(q, k, v, 0.05, enabled=True)
        self.assertEqual(plan.group_count, 8)
        self.assertEqual(plan.rel_error, 0.0)

    def test_max_groups_unreachable_refused(self):
        q, k, v = planted(protos=8, noise=0.0)
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, v, 0.05, max_groups=2, enabled=True)
        q, k, v = planted(noise=0.05)
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, v, 0.001, max_groups=2, enabled=True)

    def test_max_groups_reachable_stops_there(self):
        q, k, v = planted(noise=0.02)
        plan = plan_gqa_conversion(q, k, v, 0.5, max_groups=4, enabled=True)
        self.assertEqual(plan.group_count, 4)
        self.assertLessEqual(plan.rel_error, 0.5)

    def test_shift_guard_refuses_divergent_eval(self):
        q, k, v = planted(noise=0.02)
        plan = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        q2, k2, v2 = planted(seed=99, protos=8, noise=0.0)
        with self.assertRaises(GqaConversionError):
            assert_eval_error(q2, k2, v2, plan.groups, 0.10, enabled=True)

    def test_shift_guard_passes_same_distribution(self):
        q, k, v = planted(noise=0.02)
        plan = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        # Same seed family: identical prototypes, fresh noise/queries would
        # need prototype sharing; calibration itself must pass its ceiling.
        rel, _ = assert_eval_error(q, k, v, plan.groups, 0.10, enabled=True)
        self.assertAlmostEqual(rel, plan.rel_error, places=12)

    def test_storage_accounting_charges_metadata(self):
        out = kv_storage_bytes(
            layers=28, seq=8192, heads=32, groups=8, head_dim=128,
            bytes_per_elem=2, enabled=True,
        )
        self.assertEqual(out["full_bytes"], 2 * 28 * 8192 * 32 * 128 * 2)
        self.assertEqual(out["metadata_bytes"], 28 * 32)
        self.assertEqual(
            out["grouped_bytes"], 2 * 28 * 8192 * 8 * 128 * 2 + 28 * 32
        )
        self.assertGreater(out["ratio"], 0.25)  # metadata makes it > 1/4
        self.assertLess(out["ratio"], 0.251)
        same = kv_storage_bytes(
            layers=1, seq=16, heads=4, groups=4, head_dim=8,
            bytes_per_elem=2, enabled=True,
        )
        self.assertGreater(same["ratio"], 1.0)  # grouping nothing costs metadata

    def test_invalid_inputs_refused(self):
        q, k, v = planted()
        bad_cases = [
            lambda: plan_gqa_conversion(q, k, v, -0.1, enabled=True),
            lambda: plan_gqa_conversion(q, k, v, 1.0, enabled=True),
            lambda: plan_gqa_conversion(q, k, v, float("nan"), enabled=True),
            lambda: plan_gqa_conversion(q, k, v, 0.1, max_groups=0, enabled=True),
            lambda: plan_gqa_conversion(q, k, v, 0.1, max_groups=99, enabled=True),
            lambda: plan_gqa_conversion(q, k[:-1], v, 0.1, enabled=True),
            lambda: exact_rel_error(q, k, v, [(0, 1), (1, 2)], enabled=True),
            lambda: exact_rel_error(q, k, v, [(0, 1)], enabled=True),
            lambda: kv_storage_bytes(layers=0, seq=8, heads=4, groups=2,
                                     head_dim=8, bytes_per_elem=2, enabled=True),
            lambda: kv_storage_bytes(layers=1, seq=8, heads=4, groups=5,
                                     head_dim=8, bytes_per_elem=2, enabled=True),
        ]
        for fn in bad_cases:
            with self.assertRaises(GqaConversionError):
                fn()
        # bool / NaN / ragged inside tensors
        q_bad = [[row[:] for row in head] for head in q]
        q_bad[0][0][0] = True
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q_bad, k, v, 0.1, enabled=True)
        k_bad = [[row[:] for row in head] for head in k]
        k_bad[0][0] = k_bad[0][0][:-1]
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k_bad, v, 0.1, enabled=True)
        v_bad = [[row[:] for row in head] for head in v]
        v_bad[0][0][0] = float("inf")
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, v_bad, 0.1, enabled=True)

    def test_zero_calibration_output_refused(self):
        q, k, _ = planted()
        zero_v = [[[0.0] * 8 for _ in range(24)] for _ in range(8)]
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, zero_v, 0.1, enabled=True)

    def test_work_cap_refused_not_approximated(self):
        # heads=32, seq=256, q=64, d=64 exceeds the exact-work cap.
        heads, seq, qt, d = 32, 256, 64, 64
        q = [[[0.1] * d for _ in range(qt)] for _ in range(heads)]
        k = [[[0.1] * d for _ in range(seq)] for _ in range(heads)]
        v = [[[0.1] * d for _ in range(seq)] for _ in range(heads)]
        with self.assertRaises(GqaConversionError):
            plan_gqa_conversion(q, k, v, 0.1, enabled=True)

    def test_determinism(self):
        q, k, v = planted(noise=0.05)
        a = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        b = plan_gqa_conversion(q, k, v, 0.10, enabled=True)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
