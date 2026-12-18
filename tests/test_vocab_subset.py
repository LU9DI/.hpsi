"""Tests for night66 vocab-subset planner. Stdlib unittest only."""
import unittest

from hpsi.vocab_subset import (
    VocabSubsetConfig, VocabSubsetError, assert_eval_coverage,
    eval_coverage, extract_rows, full_argmax_is_kept, plan_vocab_subset,
    remap_tokens, storage_bytes, subset_logits, unmap_tokens,
)

ON = VocabSubsetConfig(enabled=True)
COUNTS = [100, 50, 25, 10, 5, 5, 3, 2]  # total 200


class TestVocabSubset(unittest.TestCase):
    def test_default_off_and_strict_opt_in(self):
        with self.assertRaises(VocabSubsetError):
            plan_vocab_subset(COUNTS, target_coverage=0.9,
                              config=VocabSubsetConfig())
        with self.assertRaises(TypeError):
            plan_vocab_subset(COUNTS, target_coverage=0.9,
                              config=VocabSubsetConfig(enabled=1))

    def test_smallest_covering_subset_and_certificate(self):
        plan = plan_vocab_subset(COUNTS, target_coverage=0.875, config=ON)
        self.assertEqual(plan.kept_ids, (0, 1, 2))       # 175/200 = 0.875
        self.assertAlmostEqual(plan.calibration_coverage, 0.875)
        self.assertEqual(plan.kept_fraction, 3 / 8)

    def test_mandatory_kept_even_at_zero_count(self):
        counts = [100, 100, 0, 0]
        plan = plan_vocab_subset(counts, mandatory_ids=[3],
                                 target_coverage=0.5, config=ON)
        self.assertIn(3, plan.kept_ids)
        self.assertIn(0, plan.kept_ids)  # tie 100=100 -> lower id first

    def test_tie_break_deterministic_lower_id(self):
        plan = plan_vocab_subset([10, 10, 10, 10], target_coverage=0.5,
                                 config=ON)
        self.assertEqual(plan.kept_ids, (0, 1))

    def test_max_kept_unreachable_refused(self):
        with self.assertRaises(VocabSubsetError):
            plan_vocab_subset(COUNTS, target_coverage=0.99, max_kept=2,
                              config=ON)
        with self.assertRaises(VocabSubsetError):  # mandatory > budget
            plan_vocab_subset(COUNTS, mandatory_ids=[0, 1, 2],
                              target_coverage=0.5, max_kept=2, config=ON)

    def test_remap_roundtrip_and_oov_fail_closed(self):
        plan = plan_vocab_subset(COUNTS, target_coverage=0.875, config=ON)
        self.assertEqual(remap_tokens(plan, [2, 0, 1]), [2, 0, 1])
        self.assertEqual(unmap_tokens(plan, [2, 0, 1]), [2, 0, 1])
        with self.assertRaises(VocabSubsetError):  # pruned token in batch
            remap_tokens(plan, [0, 7])
        with self.assertRaises(VocabSubsetError):  # out of range
            remap_tokens(plan, [8])
        with self.assertRaises(VocabSubsetError):  # bool is not an id
            remap_tokens(plan, [True])

    def test_extract_rows_and_logits_exact(self):
        rows = [[float(i), float(-i)] for i in range(8)]
        plan = plan_vocab_subset(COUNTS, target_coverage=0.875, config=ON)
        self.assertEqual(extract_rows(rows, plan),
                         [[0.0, 0.0], [1.0, -1.0], [2.0, -2.0]])
        logits = [0.1 * i for i in range(8)]
        self.assertEqual(subset_logits(logits, plan), [0.0, 0.1, 0.2])
        # Full argmax is token 7 (pruned): greedy would CHANGE -- the
        # honest boundary of the slice, detected, not hidden.
        self.assertFalse(full_argmax_is_kept(logits, plan))
        self.assertTrue(full_argmax_is_kept(
            [9.0, 0, 0, 0, 0, 0, 0, 0], plan))

    def test_eval_coverage_and_shift_guard(self):
        plan = plan_vocab_subset(COUNTS, target_coverage=0.875, config=ON)
        self.assertAlmostEqual(eval_coverage(plan, COUNTS), 0.875)
        shifted = [0, 0, 0, 0, 0, 0, 50, 50]  # all mass pruned
        self.assertEqual(eval_coverage(plan, shifted), 0.0)
        with self.assertRaises(VocabSubsetError):
            assert_eval_coverage(plan, shifted, ON)
        ok = VocabSubsetConfig(enabled=True, min_eval_coverage=0.8)
        self.assertAlmostEqual(assert_eval_coverage(plan, COUNTS, ok), 0.875)

    def test_storage_accounting_includes_mapping(self):
        plan = plan_vocab_subset(COUNTS, target_coverage=0.875, config=ON)
        s = storage_bytes(plan, hidden_dim=16, bytes_per_elem=2, matrices=2)
        self.assertEqual(s["full_bytes"], 8 * 16 * 2 * 2)
        self.assertEqual(s["subset_bytes_incl_mapping"],
                         3 * 16 * 2 * 2 + 3 * 4)
        self.assertLess(s["ratio"], 0.4)

    def test_invalid_inputs_fail_closed(self):
        for bad_counts in ([], [0, 0], [1, -1], [1.5, 2], [True, 2]):
            with self.assertRaises(VocabSubsetError):
                plan_vocab_subset(bad_counts, target_coverage=0.5, config=ON)
        for bad_target in (0.0, 1.5, float("nan"), True):
            with self.assertRaises(VocabSubsetError):
                plan_vocab_subset(COUNTS, target_coverage=bad_target,
                                  config=ON)
        with self.assertRaises(VocabSubsetError):  # duplicate mandatory
            plan_vocab_subset(COUNTS, mandatory_ids=[1, 1],
                              target_coverage=0.5, config=ON)
        with self.assertRaises(VocabSubsetError):  # mandatory out of range
            plan_vocab_subset(COUNTS, mandatory_ids=[99],
                              target_coverage=0.5, config=ON)

    def test_zero_count_never_added_and_target_one_is_calibration_only(self):
        plan = plan_vocab_subset([10, 0, 0], target_coverage=1.0, config=ON)
        self.assertEqual(plan.kept_ids, (0,))
        self.assertEqual(plan.calibration_coverage, 1.0)
        # ...yet unseen token 1 is still refused: certificate != guarantee.
        with self.assertRaises(VocabSubsetError):
            remap_tokens(plan, [1])

    def test_determinism(self):
        a = plan_vocab_subset(COUNTS, mandatory_ids=[7],
                              target_coverage=0.9, config=ON)
        b = plan_vocab_subset(list(COUNTS), mandatory_ids=[7],
                              target_coverage=0.9, config=ON)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
