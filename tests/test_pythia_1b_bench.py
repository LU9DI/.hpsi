"""Pythia-1B pre-registration guards: geometry, config, workflow.

No weights are downloaded or committed; the smoke is synthetic
1B-geometry tensors only. Gates are pinned to the pre-registration
(docs/decisions/2026-12-17-pythia-1b-preregistration.md) so they
cannot drift silently after a measurement.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import pythia_1b_bench as bench
from hpsi import experimental_pipeline as P


class GeometryTest(unittest.TestCase):
    def test_defaults_are_70m(self):
        self.assertEqual((P.HEAD_DIM, P.ROTARY_DIM), (64, 16))
        encoded = P.EncodedModel()
        self.assertEqual((encoded.head_dim, encoded.rotary_dim), (64, 16))
        # Non-default geometry only in the manifest: 70m bytes stable.
        self.assertNotIn("head_dim", P._manifest(encoded))

    def test_validate_geometry_fail_closed(self):
        self.assertEqual(P._validate_geometry(256, 64, 2048), (256, 64))
        for head, rotary, hidden in [(256, 63, 2048), (256, 512, 2048),
                                     (True, 64, 2048), (256, 64, 2000),
                                     (0, 0, None)]:
            with self.assertRaises(ValueError):
                P._validate_geometry(head, rotary, hidden)

    def test_manifest_geometry_both_or_none(self):
        base = dict(layers=1, stages=5, group=128, coded={}, raw={},
                    residual=[])
        P._check_manifest_schema(dict(base), 10)
        P._check_manifest_schema(
            dict(base, head_dim=256, rotary_dim=64), 10)
        with self.assertRaises(ValueError):
            P._check_manifest_schema(dict(base, head_dim=256), 10)
        with self.assertRaises(ValueError):
            P._check_manifest_schema(
                dict(base, head_dim=256, rotary_dim=63), 10)


class ConfigAndGatesTest(unittest.TestCase):
    def test_validate_config_exact_1b(self):
        cfg = dict(hidden_size=2048, num_hidden_layers=16,
                   num_attention_heads=8, vocab_size=50304,
                   intermediate_size=8192, rotary_pct=0.25)
        self.assertEqual(bench.validate_config(cfg)["head_dim"], 256)
        for key in cfg:
            bad = dict(cfg, **{key: 1})
            with self.assertRaises(ValueError):
                bench.validate_config(bad)

    def test_gates_pinned(self):
        self.assertEqual(bench.MAX_PPL_DEGRADATION, 0.05)
        self.assertEqual(bench.MIN_LINEARS, 1.9)
        self.assertEqual(bench.MAX_RSS_BYTES, 12 * 1024**3)
        base = dict(ppl=10.0, peak_rss_bytes=1)
        comp = dict(ppl=10.4, linears_payload_bytes=50,
                    dense_bytes_materialized=0, peak_rss_bytes=1)
        enc = dict(container_bytes=90, fixture_bytes=100,
                   peak_rss_bytes=1)
        _, _, checks, passed = bench.verdict(base, comp, enc, 100)
        self.assertTrue(passed, checks)
        comp["ppl"] = 10.6  # +6% degradation must fail, gate unmoved
        self.assertFalse(bench.verdict(base, comp, enc, 100)[3])


class WorkflowAndPreregTest(unittest.TestCase):
    def test_workflow_isolated_manual_no_weights_upload(self):
        text = (ROOT / "docs/ci/pythia-1b.yml").read_text()
        for needle in ("workflow_dispatch", "contents: read",
                       "github.repository_owner == github.actor",
                       "EleutherAI/pythia-1b", "pythia_1b_bench.py",
                       "path: pythia_1b.json", "if-no-files-found: error",
                       "persist-credentials: false"):
            self.assertIn(needle, text)
        self.assertNotIn("secrets.", text)
        self.assertNotIn("model.safetensors\n          path", text)

    def test_preregistration_records_gates_and_no_go(self):
        text = (ROOT / "docs/decisions/"
                "2026-12-17-pythia-1b-preregistration.md").read_text()
        for needle in ("Apache-2.0", "head_dim 256", "rotary_dim 64",
                       "PPL\ndegradation <= 5%", ">= 1.9x",
                       "dense bytes materialized == 0", "12 GiB",
                       "FINAL_GO", "BLOCKED", "NEVER committed"):
            self.assertIn(needle, text)


class SmokeTest(unittest.TestCase):
    def test_smoke_synthetic_1b_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke.json"
            proc = subprocess.run(
                [sys.executable,
                 str(ROOT / "benchmarks/pythia_1b_bench.py"),
                 "--mode", "smoke", "--workdir", tmp,
                 "--out", str(out)],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            result = json.loads(out.read_text())
            self.assertEqual(result["verdict"], "PASSOU")
            self.assertTrue(result["synthetic"])
            self.assertEqual(result["geometry"]["head_dim"], 256)
            self.assertEqual(result["geometry"]["rotary_dim"], 64)
            self.assertEqual(result["dense_bytes_materialized"], 0)
            self.assertTrue(result["finite"])


if __name__ == "__main__":
    unittest.main()
