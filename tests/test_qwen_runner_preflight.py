import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hpsi.evidence_manifest import SCHEMA as EVIDENCE_SCHEMA
from hpsi.qwen_runner_preflight import (
    BLOCKED,
    READY_DRY_RUN,
    SCHEMA,
    default_plan,
    evaluate_preflight,
)
from hpsi.release_policy import FINAL_GO_BLOCKED, FINAL_GO_ELIGIBLE

ROOT = Path(__file__).resolve().parent.parent


def plan(**over):
    # Synthetic fixture values only: no real Qwen hash/revision is
    # claimed anywhere in this test.
    base = {
        "schema": SCHEMA,
        "mode": "local",
        "execution": "dry_run",
        "model": {
            "id": "Qwen2.5-7B",
            "source": "official-source-recorded-by-owner",
            "revision": "b" * 40,
            "license": "Apache-2.0",
            "format": "safetensors",
            "pickle_allowed": False,
            "source_verified": True,
            "vulnerability_scan": {"status": "clean", "scanner": "fixture",
                                   "report_ref": "fixture-report"},
        },
        "cost": 0,
        "paid_compute": False,
        "requires_new_account": False,
        "requires_contract": False,
        "download": {"allowed": False, "downloaded_bytes": 0},
        "shards": [
            {"name": "model-00001-of-00002.safetensors", "bytes": 1000,
             "sha256": "a" * 64},
            {"name": "model-00002-of-00002.safetensors", "bytes": 500,
             "sha256": "c" * 64},
        ],
        "max_open_shards": 1,
        "resumable_checkpoint": True,
        "thresholds": {
            "min_compression_ratio": 3.50,
            "max_ppl_degradation": 0.05,
            "rss_budget_bytes": 2000,
            "latency_budget_ms_per_token": 100.0,
            "workspace_bytes": 500,
        },
        "held_out": {"protocol_id": "prereg-fixture",
                     "disjoint_from_calibration": True, "tokens": 1024},
        "evidence_manifest": None,
    }
    base.update(over)
    return base


def manifest():
    return {
        "schema": EVIDENCE_SCHEMA,
        "compression_ratio": 3.50,
        "ppl_degradation": 0.05,
        "cost": 0.0,
        "held_out": True,
        "reproducible": True,
        "honest_accounting": True,
        "hidden_dense_reconstruction": False,
        "protocol_id": "prereg-fixture",
        "artifact_sha256": "d" * 64,
        "model": {"id": "Qwen2.5-7B", "license": "Apache-2.0"},
        "public_artifact": False,
        "license_spec": {"dual_license_specified": True,
                         "spec_ref": "docs/licensing-and-final-go.md",
                         "legal_validation_complete": True},
        "restrictions": [],
    }


class TestQwenRunnerPreflight(unittest.TestCase):
    def test_ready_dry_run_never_executes_or_approves_final_go(self):
        verdict = evaluate_preflight(plan())
        self.assertEqual(verdict.state, READY_DRY_RUN, verdict.reasons)
        self.assertEqual(verdict.shard_count, 2)
        self.assertEqual(verdict.total_shard_bytes, 1500)
        self.assertEqual(verdict.peak_resident_upper_bound_bytes, 1500)
        self.assertEqual(verdict.downloaded_bytes, 0)
        self.assertFalse(verdict.executed)
        self.assertFalse(verdict.execution_authorized)
        # No held-out measurement yet: evidence and FINAL_GO blocked.
        self.assertEqual(verdict.evidence_state, BLOCKED)
        self.assertEqual(verdict.final_go, FINAL_GO_BLOCKED)

    def test_kaggle_mode_is_plan_only_no_account(self):
        verdict = evaluate_preflight(plan(mode="kaggle"))
        self.assertEqual(verdict.state, READY_DRY_RUN, verdict.reasons)
        self.assertTrue(any("pre-existing free session" in r
                            for r in verdict.restrictions))

    def test_default_template_blocked_no_invented_hashes(self):
        for mode in ("local", "kaggle"):
            verdict = evaluate_preflight(default_plan(mode))
            self.assertEqual(verdict.state, BLOCKED)
            self.assertEqual(verdict.downloaded_bytes, 0)
            self.assertEqual(verdict.final_go, FINAL_GO_BLOCKED)
            self.assertTrue(any("source not verified" in r
                                for r in verdict.reasons))

    def test_no_plan_and_unknown_keys_blocked(self):
        for bad in (None, {}, [], "x"):
            self.assertEqual(evaluate_preflight(bad).state, BLOCKED)
        p = plan()
        p["run_now"] = True
        self.assertEqual(evaluate_preflight(p).state, BLOCKED)

    def test_execution_download_account_contract_cost_blocked(self):
        cases = [
            plan(execution="execute"),
            plan(cost=0.01),
            plan(paid_compute=True),
            plan(requires_new_account=True),
            plan(requires_contract=True),
            plan(download={"allowed": True, "downloaded_bytes": 0}),
            plan(download={"allowed": False, "downloaded_bytes": 10}),
        ]
        for p in cases:
            verdict = evaluate_preflight(p)
            self.assertEqual(verdict.state, BLOCKED, p)
            self.assertFalse(verdict.execution_authorized)

    def test_unverified_source_hash_scan_blocked(self):
        mutations = [
            lambda p: p["model"].update(source_verified=False),
            lambda p: p["model"].update(revision="main"),
            lambda p: p["model"].update(format="pickle",
                                        pickle_allowed=True),
            lambda p: p["model"].update(license="proprietary"),
            lambda p: p["model"]["vulnerability_scan"].update(status=""),
            lambda p: p["shards"][0].update(sha256="xyz"),
            lambda p: p["shards"][0].update(name="../escape.safetensors"),
            lambda p: p["shards"].append(dict(p["shards"][0])),
            lambda p: p.update(shards=[]),
            lambda p: p.update(max_open_shards=2),
            lambda p: p.update(resumable_checkpoint=False),
        ]
        for mutate in mutations:
            p = plan()
            mutate(p)
            self.assertEqual(evaluate_preflight(p).state, BLOCKED, p)

    def test_thresholds_never_relaxed_rss_latency_required(self):
        mutations = [
            lambda p: p["thresholds"].update(min_compression_ratio=3.39),
            lambda p: p["thresholds"].update(max_ppl_degradation=0.051),
            lambda p: p["thresholds"].update(rss_budget_bytes=0),
            lambda p: p["thresholds"].update(
                latency_budget_ms_per_token=0),
            # Largest shard 1000 + workspace 500 > RSS budget 1499.
            lambda p: p["thresholds"].update(rss_budget_bytes=1499),
        ]
        for mutate in mutations:
            p = plan()
            mutate(p)
            self.assertEqual(evaluate_preflight(p).state, BLOCKED, p)
        stricter = plan()
        stricter["thresholds"].update(min_compression_ratio=3.50,
                                      max_ppl_degradation=0.04)
        self.assertEqual(evaluate_preflight(stricter).state, READY_DRY_RUN)

    def test_held_out_protocol_required(self):
        for over in ({"protocol_id": ""},
                     {"disjoint_from_calibration": False},
                     {"tokens": 0}):
            p = plan()
            p["held_out"].update(over)
            verdict = evaluate_preflight(p)
            self.assertEqual(verdict.state, BLOCKED, over)
            self.assertEqual(verdict.final_go, FINAL_GO_BLOCKED)

    def test_evidence_manifest_porteira(self):
        # Passing held-out manifest: eligible for owner decision only,
        # preflight still authorizes no execution.
        verdict = evaluate_preflight(plan(evidence_manifest=manifest()))
        self.assertEqual(verdict.state, READY_DRY_RUN, verdict.reasons)
        self.assertEqual(verdict.final_go, FINAL_GO_ELIGIBLE)
        self.assertFalse(verdict.execution_authorized)
        # Non-held-out manifest: FINAL_GO stays blocked.
        m = manifest()
        m["held_out"] = False
        verdict = evaluate_preflight(plan(evidence_manifest=m))
        self.assertEqual(verdict.evidence_state, BLOCKED)
        self.assertEqual(verdict.final_go, FINAL_GO_BLOCKED)

    def test_module_has_no_network_or_process_imports(self):
        source = (ROOT / "hpsi" / "qwen_runner_preflight.py").read_text()
        for forbidden in ("import socket", "import urllib", "import requests",
                          "import subprocess", "os.system", "urlopen"):
            self.assertNotIn(forbidden, source)

    def test_cli_template_and_verdict_exit_codes(self):
        tool = ROOT / "tools" / "qwen_runner_preflight.py"
        out = subprocess.run([sys.executable, str(tool), "--template",
                              "--mode", "kaggle"],
                             capture_output=True, text=True, timeout=60)
        # Template e BLOCKED por desenho: exit != 0 (regressao 29/12/2026)
        self.assertEqual(out.returncode, 2, out.stderr)
        template = json.loads(out.stdout)
        self.assertEqual(template["mode"], "kaggle")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(template))
            out = subprocess.run([sys.executable, str(tool), str(path)],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 2, out.stdout)
            self.assertEqual(json.loads(out.stdout)["state"], BLOCKED)
            path.write_text(json.dumps(plan()))
            out = subprocess.run([sys.executable, str(tool), str(path)],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stdout)
            verdict = json.loads(out.stdout)
            self.assertEqual(verdict["state"], READY_DRY_RUN)
            self.assertEqual(verdict["downloaded_bytes"], 0)
            self.assertFalse(verdict["executed"])


if __name__ == "__main__":
    unittest.main()
