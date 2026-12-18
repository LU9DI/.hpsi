import copy
import math
import unittest
from pathlib import Path

from hpsi.evidence_manifest import (
    BLOCKED,
    PASS,
    PASS_WITH_RESTRICTIONS,
    SCHEMA,
    evaluate_evidence_manifest,
    final_go_state,
)
from hpsi.release_policy import FINAL_GO_BLOCKED, FINAL_GO_ELIGIBLE

ROOT = Path(__file__).resolve().parent.parent


def manifest(**over):
    base = {
        "schema": SCHEMA,
        "compression_ratio": 3.40,
        "ppl_degradation": 0.05,
        "cost": 0.0,
        "held_out": True,
        "reproducible": True,
        "honest_accounting": True,
        "hidden_dense_reconstruction": False,
        "protocol_id": "prereg-2026-12-18",
        "artifact_sha256": "a" * 64,
        "model": {"id": "Qwen2.5-7B", "license": "Apache-2.0"},
        "public_artifact": True,
        "license_spec": {
            "dual_license_specified": True,
            "spec_ref": "docs/licensing-and-final-go.md",
            "legal_validation_complete": True,
        },
        "restrictions": [],
    }
    base.update(over)
    return base


class TestEvidenceManifestGate(unittest.TestCase):
    def test_no_manifest_blocked_and_final_go_blocked(self):
        for bad in (None, {}, [], "x"):
            self.assertEqual(evaluate_evidence_manifest(bad).state, BLOCKED)
            self.assertEqual(final_go_state(bad), FINAL_GO_BLOCKED)

    def test_clean_pass_is_not_final_go(self):
        verdict = evaluate_evidence_manifest(manifest())
        self.assertEqual(verdict.state, PASS)
        self.assertFalse(verdict.final_go_approved)
        self.assertEqual(final_go_state(manifest()), FINAL_GO_ELIGIBLE)

    def test_restrictions_separate_from_pass_and_blocked(self):
        m = manifest(restrictions=["70m scope only"])
        verdict = evaluate_evidence_manifest(m)
        self.assertEqual(verdict.state, PASS_WITH_RESTRICTIONS)
        self.assertIn("70m scope only", verdict.restrictions)

    def test_pending_legal_validation_is_restriction_not_silent(self):
        m = manifest()
        m["license_spec"]["legal_validation_complete"] = False
        verdict = evaluate_evidence_manifest(m)
        self.assertEqual(verdict.state, PASS_WITH_RESTRICTIONS)
        self.assertTrue(any("legal validation" in r for r in verdict.restrictions))

    def test_public_artifact_without_specified_license_blocked(self):
        m = manifest()
        m["license_spec"] = {"dual_license_specified": False}
        self.assertEqual(evaluate_evidence_manifest(m).state, BLOCKED)
        m2 = manifest()
        del m2["license_spec"]
        self.assertEqual(evaluate_evidence_manifest(m2).state, BLOCKED)

    def test_private_artifact_without_spec_is_restricted_not_pass(self):
        m = manifest(public_artifact=False)
        m["license_spec"] = {"dual_license_specified": False,
                             "legal_validation_complete": False}
        self.assertEqual(evaluate_evidence_manifest(m).state,
                         PASS_WITH_RESTRICTIONS)

    def test_thresholds_and_cost_are_hard(self):
        self.assertEqual(evaluate_evidence_manifest(
            manifest(compression_ratio=3.399)).state, BLOCKED)
        self.assertEqual(evaluate_evidence_manifest(
            manifest(ppl_degradation=0.051)).state, BLOCKED)
        self.assertEqual(evaluate_evidence_manifest(
            manifest(cost=0.01)).state, BLOCKED)
        self.assertEqual(evaluate_evidence_manifest(
            manifest(compression_ratio=math.nan)).state, BLOCKED)

    def test_missing_or_wrong_fields_blocked(self):
        for key in ("schema", "protocol_id", "artifact_sha256", "model",
                    "held_out", "reproducible", "honest_accounting",
                    "hidden_dense_reconstruction"):
            m = manifest()
            del m[key]
            self.assertEqual(evaluate_evidence_manifest(m).state, BLOCKED, key)
        self.assertEqual(evaluate_evidence_manifest(
            manifest(schema="evidence_manifest/v0")).state, BLOCKED)
        self.assertEqual(evaluate_evidence_manifest(
            manifest(artifact_sha256="xyz")).state, BLOCKED)
        m = manifest()
        m["model"] = {"id": "Qwen2.5-7B", "license": "proprietary"}
        self.assertEqual(evaluate_evidence_manifest(m).state, BLOCKED)

    def test_bool_is_not_a_number(self):
        self.assertEqual(evaluate_evidence_manifest(
            manifest(compression_ratio=True)).state, BLOCKED)

    def test_doc_records_rule(self):
        doc = (ROOT / "docs" / "licensing-and-final-go.md").read_text()
        for needle in ("evidence_manifest/v1", "PASS_WITH_RESTRICTIONS",
                       "before any public artifact", "BLOCKED"):
            self.assertIn(needle, doc)


if __name__ == "__main__":
    unittest.main()
