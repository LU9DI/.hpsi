import math
import unittest
from pathlib import Path

from hpsi.release_policy import (
    ACCEPTED_EXTERNAL_INPUT,
    EXTERNAL_CODE_CONTRIBUTIONS_OPEN,
    FINAL_GO_BLOCKED,
    FINAL_GO_ELIGIBLE,
    FINAL_LICENSE_ADOPTED,
    KILL_CRITERIA,
    MAX_PPL_DEGRADATION,
    MIN_COMPRESSION_RATIO,
    QWEN25_7B_WEIGHTS_LICENSE,
    THIRD_PARTY_RELICENSED,
    Measurement,
    evaluate_final_go,
    kill_criteria_triggered,
)

ROOT = Path(__file__).resolve().parent.parent


def passing(**kw):
    base = dict(
        compression_ratio=3.50,
        ppl_degradation=0.05,
        cost=0.0,
        reproducible=True,
        honest_accounting=True,
        hidden_dense_reconstruction=False,
    )
    base.update(kw)
    return Measurement(**base)


class TestFinalGoGate(unittest.TestCase):
    def test_thresholds_are_preregistered_values(self):
        self.assertEqual(MIN_COMPRESSION_RATIO, 3.50)
        self.assertEqual(MAX_PPL_DEGRADATION, 0.05)

    def test_no_measurement_is_blocked(self):
        verdict = evaluate_final_go(None)
        self.assertEqual(verdict.state, FINAL_GO_BLOCKED)
        self.assertTrue(verdict.blocked)

    def test_boundary_pass_is_only_eligible_never_approved(self):
        verdict = evaluate_final_go(passing())
        self.assertEqual(verdict.state, FINAL_GO_ELIGIBLE)
        self.assertNotIn("APPROVED", verdict.state.replace("ELIGIBLE", ""))

    def test_below_compression_blocked(self):
        self.assertTrue(evaluate_final_go(passing(compression_ratio=3.499)).blocked)
        # Regressao 29/12/2026: 3.45 passava no gate divergente 3.40;
        # gate unico e o mais estrito, 3.50.
        self.assertTrue(evaluate_final_go(passing(compression_ratio=3.45)).blocked)

    def test_above_ppl_blocked(self):
        self.assertTrue(evaluate_final_go(passing(ppl_degradation=0.050001)).blocked)

    def test_any_cost_blocked(self):
        self.assertTrue(evaluate_final_go(passing(cost=0.01)).blocked)

    def test_nonfinite_blocked(self):
        for bad in (math.nan, math.inf, -math.inf):
            self.assertTrue(evaluate_final_go(passing(compression_ratio=bad)).blocked)
            self.assertTrue(evaluate_final_go(passing(ppl_degradation=bad)).blocked)
            self.assertTrue(evaluate_final_go(passing(cost=bad)).blocked)

    def test_unreproducible_dishonest_or_dense_blocked(self):
        self.assertTrue(evaluate_final_go(passing(reproducible=False)).blocked)
        self.assertTrue(evaluate_final_go(passing(honest_accounting=False)).blocked)
        self.assertTrue(
            evaluate_final_go(passing(hidden_dense_reconstruction=True)).blocked
        )


class TestKillCriteria(unittest.TestCase):
    def test_passing_measurement_triggers_nothing(self):
        self.assertEqual(kill_criteria_triggered(passing()), ())

    def test_missed_thresholds_and_cost_trigger(self):
        triggered = kill_criteria_triggered(passing(compression_ratio=3.0, cost=1.0))
        self.assertIn(KILL_CRITERIA[0], triggered)
        self.assertIn(KILL_CRITERIA[1], triggered)

    def test_legal_and_provenance_triggers(self):
        triggered = kill_criteria_triggered(
            None, legal_validation_failed=True, provenance_contaminated=True
        )
        self.assertIn(KILL_CRITERIA[2], triggered)
        self.assertIn(KILL_CRITERIA[3], triggered)

    def test_five_criteria_recorded(self):
        self.assertEqual(len(KILL_CRITERIA), 5)


class TestLicensingPolicy(unittest.TestCase):
    def test_no_final_license_and_no_relicensing(self):
        self.assertFalse(FINAL_LICENSE_ADOPTED)
        self.assertFalse(THIRD_PARTY_RELICENSED)
        self.assertEqual(QWEN25_7B_WEIGHTS_LICENSE, "Apache-2.0")
        self.assertTrue((ROOT / "LICENSE").exists())
        self.assertIn("dual", (ROOT / "LICENSE").read_text().lower())
        self.assertIn("pending legal", (ROOT / "LICENSE").read_text().lower())

    def test_external_code_closed_only_reports_and_ideas(self):
        self.assertFalse(EXTERNAL_CODE_CONTRIBUTIONS_OPEN)
        self.assertEqual(set(ACCEPTED_EXTERNAL_INPUT), {"bug_report", "idea"})

    def test_docs_record_policy_and_readme_is_anonymous(self):
        doc = (ROOT / "docs" / "licensing-and-final-go.md").read_text()
        for needle in (
            "dual",
            "restrictive public license",
            "paid commercial license",
            "pending legal validation",
            "Qwen2.5-7B weights remain under Apache-2.0",
            ">= 3.50x",
            "<= +5%",
            "zero cost",
            "Kill criteria",
        ):
            self.assertIn(needle, doc)
        readme = (ROOT / "README.md").read_text()
        section = readme.split("## 12.", 1)[1]
        self.assertNotIn("Lucas", section)
        self.assertNotIn("CNPJ", section)
        contributing = (ROOT / "CONTRIBUTING.md").read_text()
        self.assertIn("closed", contributing)
        self.assertIn("Bug reports", contributing)


if __name__ == "__main__":
    unittest.main()
