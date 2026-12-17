"""Unit tests for the whole-model G9 bench gates (no fixture needed).

The real paired measurement runs via docs/ci/whole-model-g9.yml
(install at .github/workflows/whole-model-g9.yml; Workflows
permission pending, see preregistration doc); here only the pre-registered verdict arithmetic
and the no-GO contract are pinned.
"""
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "whole_model_g9_bench", ROOT / "benchmarks/whole_model_g9_bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _inputs(ppl=5.086, payload=18874368, dense=0, rss=500_000_000,
            container=122026740):
    enc = dict(container_bytes=container, fixture_bytes=166029852,
               fp16_linears_bytes=37748736)
    base = dict(ppl=5.050, peak_rss_bytes=rss)
    comp = dict(ppl=ppl, linears_payload_bytes=payload,
                dense_bytes_materialized=dense, peak_rss_bytes=rss)
    return enc, base, comp


class TestWholeModelG9Verdict(unittest.TestCase):
    def test_recorded_experimental_values_pass(self):
        deg, compression, checks, passed = bench.verdict(*_inputs())
        self.assertAlmostEqual(compression, 2.0)
        self.assertLess(deg, 0.05)
        self.assertTrue(all(checks.values()))
        self.assertTrue(passed)

    def test_each_gate_can_fail(self):
        for kwargs in (dict(ppl=6.0), dict(payload=30_000_000),
                       dict(dense=1), dict(rss=3 * 1024**3),
                       dict(container=200_000_000)):
            _, _, checks, passed = bench.verdict(*_inputs(**kwargs))
            self.assertFalse(passed, kwargs)
            self.assertFalse(all(checks.values()), kwargs)

    def test_thresholds_are_the_preregistered_ones(self):
        self.assertEqual(bench.MAX_PPL_DEGRADATION, 0.05)
        self.assertEqual(bench.MIN_COMPRESSION, 1.9)
        self.assertEqual(bench.MAX_PEAK_RSS_BYTES, 2 * 1024**3)
        self.assertEqual(bench.SEED, 20261217)


class TestWorkflowSourceRunsRealBench(unittest.TestCase):
    """Regression guard (2026-12-17): the published workflow once only
    ran these unit tests, so no whole-model JSON was ever generated.
    The docs/ci source of truth must keep the fixture download (pinned
    revision + SHA-256) and the bench invocation that emits the JSON."""

    def test_docs_ci_workflow_measures_whole_model(self):
        yml = (ROOT / "docs" / "ci" / "whole-model-g9.yml").read_text()
        for needle in (
            "workflow_dispatch",
            "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd",
            "benchmarks/whole_model_g9_bench.py --mode all",
            "--out whole_model_g9.json",
            "if-no-files-found: error",
        ):
            self.assertIn(needle, yml)


class TestStageMs(unittest.TestCase):
    """stage_ms breakdown: kernel lookup/matmul vs other (residual)."""

    def test_stage_summary_medians_and_residual(self):
        out = bench.stage_summary([3.0, 3.2, 3.1], [2.0, 2.2, 2.1])
        self.assertAlmostEqual(out["forward_ms_median"], 3100.0)
        self.assertAlmostEqual(out["kernel_lookup_matmul_ms_median"], 2100.0)
        self.assertAlmostEqual(out["other_ms_median"], 1000.0)

    def test_stage_summary_other_clamped_at_zero(self):
        out = bench.stage_summary([1.0], [1.5])
        self.assertEqual(out["other_ms_median"], 0.0)

    def test_timed_buckets_count_calls_without_keyerror(self):
        # Regression: _STAGE once initialized "rans_calls" while the
        # bucket is "rans_decode", so _timed raised
        # KeyError: 'rans_decode_calls' on the first decode in CI.
        saved = dict(bench._STAGE)
        try:
            for bucket in ("rans_decode", "kernel"):
                # Do not create the counter here: a missing
                # "<bucket>_calls" key is exactly the bug.
                calls_before = bench._STAGE.get(bucket + "_calls", 0)
                self.assertEqual(
                    bench._timed(bucket, lambda: 42)(), 42)
                self.assertEqual(bench._STAGE[bucket + "_calls"],
                                 calls_before + 1)
                self.assertGreaterEqual(bench._STAGE[bucket + "_s"], 0.0)
        finally:
            bench._STAGE.clear()
            bench._STAGE.update(saved)

    def test_stage_summary_subtimers_split_other(self):
        sub = dict(gelu=[0.6, 0.62, 0.58], ln=[0.05] * 3,
                   rotary=[0.02] * 3, embed=[0.01] * 3, cast=[0.02] * 3,
                   attn=[0.15] * 3, raw_matmul=[0.1] * 3)
        out = bench.stage_summary([3.1, 3.1, 3.1], [2.1, 2.1, 2.1], sub)
        self.assertAlmostEqual(out["other_ms_median"], 1000.0)
        self.assertAlmostEqual(out["gelu_ms_median"], 600.0)
        self.assertAlmostEqual(out["ln_ms_median"], 50.0)
        self.assertAlmostEqual(out["rotary_ms_median"], 20.0)
        self.assertAlmostEqual(out["embed_ms_median"], 10.0)
        self.assertAlmostEqual(out["cast_ms_median"], 20.0)
        self.assertAlmostEqual(out["attn_ms_median"], 150.0)
        self.assertAlmostEqual(out["raw_matmul_ms_median"], 100.0)
        self.assertAlmostEqual(out["other_unattributed_ms_median"], 50.0)
        # Sub-medians exceeding other (timer noise) clamp, never < 0.
        over = bench.stage_summary(
            [1.0], [0.9], {b: [0.5] for b in bench.SUB_BUCKETS})
        self.assertEqual(over["other_unattributed_ms_median"], 0.0)

    def test_bench_emits_stage_ms(self):
        src = (ROOT / "benchmarks/whole_model_g9_bench.py").read_text()
        for needle in ("stage_ms", "rans_decode_ms",
                       "kernel_lookup_matmul_ms_median", "other_ms_median",
                       "install_stage_timers", "gelu", "rotary",
                       "other_unattributed_ms_median", "profile=_PROFILE",
                       "attn", "raw_matmul"):
            self.assertIn(needle, src)


class TestCanonicalResultJson(unittest.TestCase):
    """benchmarks/results/whole_model_g9.json: auditable record of CI
    run 50174323559 (post-GELU, main bf4cee0); unobtained artifact
    fields stay null, never invented."""

    def test_canonical_json_contract(self):
        row = json.loads((ROOT / "benchmarks/results/"
                          "whole_model_g9.json").read_text())
        self.assertEqual(row["g9"], "PASS_WITH_RESTRICTIONS")
        self.assertEqual(row["final_go"], "BLOCKED")
        self.assertEqual(row["verdict"], "PASSOU")
        self.assertEqual(row["compressed"]["dense_bytes_materialized"], 0)
        self.assertLess(row["container_bytes"], row["fixture_bytes"])
        self.assertLessEqual(row["ppl_degradation"], 0.05)
        self.assertGreaterEqual(row["linears_compression"], 1.9)
        self.assertEqual(
            row["fixture_sha256"],
            "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd")
        self.assertTrue(all(row["checks"].values()))
        # post-GELU rerun pins (verbatim log values, run 50174323559)
        self.assertIn("50174323559", row["provenance"]["ci_run"])
        self.assertEqual(row["latency_ratio"], 0.7486797933343218)
        self.assertLess(row["latency_ratio"], 1.0)
        self.assertEqual(row["ppl_degradation"], 0.02395264874017955)
        self.assertEqual(row["baseline"]["latency_s_median"],
                         2.265277533999992)
        self.assertEqual(row["compressed"]["latency_s_median"],
                         1.695967515999996)
        self.assertEqual(row["baseline"]["peak_rss_bytes"], 1034989568)
        self.assertEqual(row["compressed"]["peak_rss_bytes"], 670879744)
        self.assertEqual(row["numeric_diff"]["top1_agreement"],
                         0.93359375)
        self.assertEqual(
            row["metrics_sha256"],
            "e7033c2faafae6cfc54bce4173550ef5ad8c118f711e92866b"
            "38359d5f44373c")
        stage = row["compressed"]["stage_ms"]
        self.assertEqual(stage["kernel_lookup_matmul_ms_median"],
                         1149.6659749999908)
        self.assertEqual(stage["other_ms_median"], 546.3015410000053)
        self.assertEqual(stage["gelu_ms_median"], 49.02821099997823)
        self.assertEqual(stage["other_unattributed_ms_median"],
                         463.1370830000491)
        # honesty: artifact-only fields not obtained, never invented
        self.assertIsNone(row["container_sha256"])
        self.assertIsNone(row["eval_ids_sha256"])


if __name__ == "__main__":
    unittest.main()
