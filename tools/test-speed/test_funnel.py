import unittest

from funnel import (calib_stats_usable, funnel_audit,
                    stage_a_decision, stage_b_decision,
                    timing_report)
from triage import cache_key, cache_usable

COMMON = {"code_config_sha256": "a", "inputs_sha256": "b",
          "environment": "kaggle-t4", "dtype": "bf16"}


class StageA(unittest.TestCase):
    def test_ok(self):
        self.assertEqual(
            stage_a_decision(0, 4.25, 64, 0.085).action, "continue")

    def test_dense_materialized_aborts(self):
        self.assertEqual(
            stage_a_decision(1024, 4.25, 64, 0.085).action, "abort")

    def test_bpw_alignment_rmse_abort(self):
        self.assertEqual(
            stage_a_decision(0, 4.51, 64, 0.08).action, "abort")
        self.assertEqual(
            stage_a_decision(0, 4.25, 32, 0.08).action, "abort")
        self.assertEqual(
            stage_a_decision(0, 4.25, 64, 0.20).action, "abort")


class StageB(unittest.TestCase):
    def test_v17_replay_aborts_on_agg(self):
        # v17: agg +8,79% passa B; pior +18,14% passa B.
        # B sozinho nao mata v17 — checkpoints de encode mandam.
        d = stage_b_decision(8.79, 18.14, 0.20, True)
        self.assertEqual(d.action, "full_eval")

    def test_clearly_dead_aborts(self):
        self.assertEqual(
            stage_b_decision(9.5, 15.0, 0.15, True).action, "abort")
        self.assertEqual(
            stage_b_decision(6.0, 23.0, 0.15, True).action, "abort")

    def test_near_gate_never_aborts(self):
        self.assertEqual(
            stage_b_decision(5.5, 7.0, 0.18, True).action,
            "full_eval")

    def test_bad_sample_is_protocol_abort(self):
        self.assertEqual(
            stage_b_decision(1.0, 1.0, 0.20, False).action, "abort")
        self.assertEqual(
            stage_b_decision(1.0, 1.0, 0.50, True).action, "abort")


class CacheExtra(unittest.TestCase):
    def _calib(self, kind):
        return {**COMMON, "model_revision": "r", "shard_sha256": "s",
                "cal_domains": ["wiki"], "cal_seqs_per_domain": 16,
                "cal_offsets": [128], "seq_len": 512,
                "capture_code_sha256": "c",
                "activation_kind": kind, "stats_schema": "v1"}

    def test_raw_vs_propagated_different_keys(self):
        self.assertNotEqual(cache_key("calib_stats", self._calib("raw")),
                            cache_key("calib_stats",
                                      self._calib("propagated")))

    def test_qronos_needs_propagated(self):
        self.assertFalse(calib_stats_usable(self._calib("raw"),
                                            "propagated"))
        self.assertTrue(calib_stats_usable(
            self._calib("propagated"), "propagated"))

    def test_fp16_nll_fail_closed(self):
        cfg = {**COMMON, "model_revision": "r", "shard_sha256": "s",
               "eval_windows": ["w1"], "tokenizer_sha256": "t",
               "seq_len": 512, "perplexity_code_sha256": "p",
               "gpu_arch": "sm_75"}
        self.assertTrue(cache_usable("fp16_nll_per_window", cfg))
        del cfg["inputs_sha256"]
        self.assertFalse(cache_usable("fp16_nll_per_window", cfg))
        with self.assertRaises(ValueError):
            cache_key("fp16_nll_per_window", cfg)


class TimingAudit(unittest.TestCase):
    def test_shares_and_missing(self):
        r = timing_report({"t_load": 100, "t_quant": 300})
        self.assertEqual(r.total_s, 400)
        self.assertAlmostEqual(r.shares["t_quant"], 0.75)
        self.assertIn("t_eval_ppl", r.missing)

    def test_funnel_audit_false_negative(self):
        recs = [{"stage_rejected": "B", "full_agg_pct": 4.0},
                {"stage_rejected": "B", "full_agg_pct": 12.0},
                {"stage_rejected": None, "full_agg_pct": 4.5}]
        a = funnel_audit(recs)
        self.assertEqual(a["false_negatives"], 1)
        self.assertEqual(a["audited_rejected"], 2)


if __name__ == "__main__":
    unittest.main()
