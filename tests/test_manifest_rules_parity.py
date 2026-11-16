"""Differential test: the Python half of the manifest ``rules`` contract.

Reads `tests/fixtures/manifest_rules_cases.json` and evaluates each case through
`hpsi.check_manifest_rules`. The Rust suite
(`crates/hpsi-ops/tests/manifest_rules_parity.rs`) reads the same file and
evaluates it through `hpsi_ops::check_manifest_rules`. Neither implementation
calls the other and this test never shells out to Rust, so agreement on the kind,
the severity, the subject and the rendered detail of every breach is evidence
about the contract.

The table is pure on purpose: what the rules *mean* does not depend on whether the
artifact declares its tensors as a `.safetensors` header or as container
provenance. Only where the two name sets come from differs.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_hpsi_container as hpsi  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "manifest_rules_cases.json"


def cases() -> list[dict]:
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert document["format"] == "hpsi-manifest-rules-cases"
    return document["cases"]


class ManifestRulesParityTests(unittest.TestCase):
    def test_the_shared_table_covers_every_rule_and_every_severity(self) -> None:
        table = cases()
        self.assertGreaterEqual(len(table), 15)
        self.assertEqual(len({case["id"] for case in table}), len(table), "ids must be unique")

        breaches = [breach for case in table for breach in case["expect"]]
        self.assertTrue(breaches, "no case expects a breach")
        self.assertEqual({breach["kind"] for breach in breaches}, set(hpsi.RULE_BREACH_KINDS))
        self.assertEqual({breach["severity"] for breach in breaches}, set(hpsi.RULE_SEVERITIES))
        self.assertEqual(
            {case["rules"]["unknown_tensors"] for case in table},
            set(hpsi.UNKNOWN_TENSOR_POLICIES),
        )
        for key in ("require_sha256", "require_all_source_tensors"):
            self.assertEqual(
                {case["rules"][key] for case in table}, {True, False}, f"both {key} values"
            )
        self.assertTrue(any(case["expect"] == [] for case in table), "no clean case")

    def test_every_case_produces_exactly_the_documented_breaches(self) -> None:
        for case in cases():
            with self.subTest(case=case["id"]):
                produced = hpsi.check_manifest_rules(
                    case["rules"], case["entries"], case["declared"]
                )
                self.assertEqual(produced, case["expect"])

    def test_the_vocabulary_constants_match_the_parser(self) -> None:
        # The constants the table and the checker use are the ones the manifest
        # parser accepts, so a new policy cannot be added to one side only.
        self.assertEqual(hpsi.UNKNOWN_TENSOR_POLICIES, ("reject", "report"))
        self.assertEqual(
            hpsi.RULE_BREACH_KINDS, ("unknown_tensor", "omitted_source_tensor")
        )
        self.assertEqual(hpsi.RULE_SEVERITIES, ("violation", "finding"))


if __name__ == "__main__":
    unittest.main()
