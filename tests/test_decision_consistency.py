"""Fail-closed pin: PR #121 decision status on current surfaces.

Historical decision records keep their original wording; only the
current-status surfaces (README, launch checklist) must match
docs/decisions/2026-12-16-pr121-decisions.md. If a surface is
missing/unreadable or drifts, this fails instead of passing silently.
"""
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SURFACES = ("README.md", "docs/launch-checklist.md", "SECURITY.md")
# Generated index: forbidden-scan only, plus its no-general-GO pin;
# regeneration dropping that line is drift and must fail closed.
GENERATED = "docs/specs-index.md"
RECORD = "docs/decisions/2026-12-16-pr121-decisions.md"

REQUIRED = (
    "R-2 is closed",
    "OD-01 is ratified",
    "G9 is reopened",
    "G9 is not approved or",
    "no final GO",
    "CI not green",
    "Workflows permission",
    RECORD,
)
FORBIDDEN = (
    "R-2 not declared closed",
    "R-2 not\n      declared closed",
    "OD-01 ratification pending",
    "G9 stays blocked",
    "G9 BLOCKED",
    "G9 approved",
    "final GO approved",
    "general GO approved",
    # Affirmative variants that must not bypass the pin by rewording.
    "G9 is approved", "G9 was approved", "G9 has been approved",
    "G9: approved", "G9 is executed", "G9 was executed",
    "final GO is approved", "final GO granted", "final GO declared",
    "R-2 is open", "R-2 is reopened", "OD-01 is pending",
    "OD-01 rejected", "CI is green", "CI green on GitHub",
    "G9 approval granted", "G9 go-ahead", "GO final aprovado",
    "G9 aprovado", "G0 is not approved", "gate G0 is not approved",
)
# Checklist items that must stay open while there is no final GO /
# CI is not green; ticking one without a new decision record fails.
OPEN_ITEMS = (
    "CI workflow pushed and green on GitHub",
    "G2-G9, R-2/R-2a/R-2b/R-2c, B3.6 passed gate by gate",
    "Final license chosen and applied by the owner",
    "Monetization route decided",
    "Release/tag and public announcement",
)


class TestDecisionConsistency(unittest.TestCase):
    def test_current_surfaces_match_pr121_record(self):
        record = (ROOT / RECORD).read_text(encoding="utf-8")
        flat_record = " ".join(record.split()).lower()
        for phrase in ("r-2 is closed", "od-01 is ratified",
                       "g9 is reopened", "g9 is not approved or",
                       "no final go", "ci is still not green",
                       "workflows permission"):
            self.assertIn(phrase, flat_record)
        for phrase in FORBIDDEN:
            self.assertNotIn(" ".join(phrase.split()).lower(), flat_record,
                             f"record has affirmative: {phrase!r}")
        for rel in SURFACES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            flat = " ".join(text.split()).lower()
            for phrase in REQUIRED:
                self.assertIn(" ".join(phrase.split()).lower(), flat,
                              f"{rel} missing: {phrase!r}")
            for phrase in FORBIDDEN:
                self.assertNotIn(" ".join(phrase.split()).lower(), flat,
                                 f"{rel} has superseded/affirmative: {phrase!r}")



    def test_generated_index_no_affirmative_drift(self):
        text = (ROOT / GENERATED).read_text(encoding="utf-8")
        flat = " ".join(text.split()).lower()
        self.assertIn("no general go", flat)
        for phrase in FORBIDDEN:
            self.assertNotIn(" ".join(phrase.split()).lower(), flat,
                             f"{GENERATED} has affirmative: {phrase!r}")

    def test_checklist_open_items_stay_open(self):
        text = (ROOT / "docs/launch-checklist.md").read_text(
            encoding="utf-8")
        self.assertIn("(not launched; owner order required)", text)
        for item in OPEN_ITEMS:
            self.assertRegex(
                text, r"(?m)^- \[ \] " + re.escape(item),
                f"checklist item must stay unchecked: {item!r}")
            self.assertNotRegex(
                text, r"(?m)^- \[[xX]\] " + re.escape(item))

    def test_evidence_refs_on_surfaces_exist(self):
        # A cited evidence path that is missing/empty is drift, not
        # evidence: fail closed instead of trusting the citation.
        for rel in SURFACES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            refs = set(re.findall(
                r"(?:docs|benchmarks)/[\w./-]+\.(?:md|py|yml)", text))
            self.assertTrue(refs, f"{rel}: no evidence refs found")
            for ref in sorted(refs):
                target = ROOT / ref
                self.assertTrue(target.is_file() and target.stat().st_size,
                                f"{rel} cites missing/empty: {ref}")


if __name__ == "__main__":
    unittest.main()
