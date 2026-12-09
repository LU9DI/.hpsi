"""D-15AD G1 characterization for identity uniqueness.

The fixture records current behavior per dialect. The target objects are
D-15AA/D4 data for G2/G3 and are never parsed as production expectations here.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_hpsi_container as hpsi  # noqa: E402
import manifest_v3  # noqa: E402

FIXTURE = REPO_ROOT / "tests" / "fixtures" / "identity_uniqueness_cases.json"
ENCODING = REPO_ROOT / "tests" / "fixtures" / "identity_message_encoding_cases.json"


def load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def evaluate(version: str, document: dict) -> tuple[str, str | None, str]:
    if version == "v3":
        raw = json.dumps(document, ensure_ascii=False).encode("utf-8")
        try:
            manifest_v3.parse_document(raw)
            return "accept", None, ""
        except manifest_v3.Rejected as error:
            return "reject", error.failure.code, error.failure.detail
    try:
        hpsi.ArchitectureOracle.load_document(document)
        return "accept", None, ""
    except hpsi.HpsiFormatError as error:
        return "reject", None, str(error)


class IdentityUniquenessCharacterizationTests(unittest.TestCase):
    def test_the_fixture_covers_the_g1_ids_and_categories(self) -> None:
        document = load_fixture()
        self.assertEqual(document["format"], "hpsi-identity-uniqueness-cases")
        self.assertEqual(document["version"], 1)
        self.assertEqual(
            [case["id"] for case in document["cases"]],
            ["G01", "G02", "G03", "G04", "G05", "G05b", "G06", "G07", "G08",
             "G09", "G10", "G11", "G12", "G13", "G14", "G16", "G17"],
        )
        self.assertEqual(document["case_ids"], [case["id"] for case in document["cases"]])
        self.assertEqual(len(document["case_ids"]), 17)
        self.assertEqual(len(set(document["case_ids"])), 17)
        categories = {case["category"] for case in document["cases"]}
        for required in (
            "cross_literal_pure", "declared_alias_alias", "intra_aliases",
            "intra_role_evidence", "intra_role_evidence_discarded",
            "self_alias_explicit", "self_alias_derived", "cross_literal_derived",
            "effective_alias_alias", "duplicate_name",
            "effective_alias_alias_derived", "self_and_cross", "order_inversion",
            "positive_control", "evidence_not_effective",
        ):
            self.assertIn(required, categories)
        for case in document["cases"]:
            self.assertIsInstance(case["order"], str)
            self.assertTrue(case["order"])
            self.assertIsInstance(case["notes"], list)
            self.assertTrue(case["notes"])
            self.assertTrue(all(isinstance(note, str) and note for note in case["notes"]))
            for version in ("v1", "v2", "v3"):
                self.assertIn(version, case["documents"])
                for dialect in ("rust", "python"):
                    expected = case["expect"][version][dialect]
                    self.assertIn(expected["verdict"], ("accept", "reject"))
                    self.assertIsInstance(expected["message"], str)

    def test_current_behavior_matches_the_characterization(self) -> None:
        document = load_fixture()
        for case in document["cases"]:
            for version in ("v1", "v2", "v3"):
                verdict, code, message = evaluate(version, case["documents"][version])
                expected = case["expect"][version]["python"]
                self.assertEqual(
                    verdict,
                    expected["verdict"],
                    f"{case['id']} {version}: verdict differs; actual message={message!r}",
                )
                self.assertEqual(code, expected["code"], f"{case['id']} {version}: code differs")
                if verdict == "reject":
                    self.assertEqual(
                        message,
                        expected["message"],
                        f"{case['id']} {version}: message differs",
                    )

    def test_the_known_v2_entry_discard_divergence_is_recorded(self) -> None:
        document = load_fixture()
        case = next(item for item in document["cases"] if item["id"] == "G05b")
        self.assertEqual(case["expect"]["v2"]["rust"]["verdict"], "accept")
        self.assertEqual(case["expect"]["v2"]["python"]["verdict"], "reject")
        self.assertTrue(
            any(
                item["case"] == "G05b"
                and item["version"] == "v2"
                and item["rust"] == "accept"
                and item["python"] == "reject"
                for item in document["divergences"]
            )
        )

    def test_targets_are_complete_data_and_are_not_executed(self) -> None:
        document = load_fixture()
        expected_targets = {"G01", "G02", "G08", "G09", "G13", "G14"}
        for case in document["cases"]:
            if case["id"] in expected_targets:
                self.assertIn("target", case)
                self.assertTrue(case["target"])
                for version, target in case["target"].items():
                    self.assertIn(version, ("v1", "v2"))
                    self.assertEqual(target["verdict"], "reject")
                    rust = target["messages"]["rust"]
                    self.assertEqual(rust, target["messages"]["python"])
                    self.assertTrue(rust.startswith('alias "'))
                    self.assertFalse(rust.startswith("alias_entry:"))
                    self.assertNotIn("{alias_entry}", rust)
                    self.assertTrue(rust.endswith("; one name belongs to one parameter"))
            else:
                self.assertNotIn("target", case)

    def test_encoding_cases_are_well_formed_target_data_only(self) -> None:
        document = json.loads(ENCODING.read_text(encoding="utf-8"))
        self.assertEqual(document["format"], "hpsi-identity-message-encoding-cases")
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["case_count"], 10)
        self.assertEqual(len(document["cases"]), 10)
        ids = set()
        for row in document["cases"]:
            self.assertTrue(row["id"].startswith("G15-"))
            ids.add(row["id"])
            for field in ("alias", "alias_entry", "canonical_entry", "expected_message"):
                self.assertIsInstance(row[field], str)
            message = row["expected_message"]
            self.assertTrue(message.startswith('alias "'))
            self.assertTrue(message.endswith("; one name belongs to one parameter"))
            self.assertNotIn("alias_entry:", message)
        self.assertEqual(len(ids), 10)

    def test_parsing_the_fixture_does_not_mutate_it(self) -> None:
        before = FIXTURE.read_bytes()
        document = load_fixture()
        for case in document["cases"]:
            for version in ("v1", "v2", "v3"):
                evaluate(version, case["documents"][version])
        self.assertEqual(before, FIXTURE.read_bytes(), "G18: parsing must not modify the fixture")


if __name__ == "__main__":
    unittest.main()

