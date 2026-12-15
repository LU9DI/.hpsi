"""Guards for the G0-09 proposal + synthetic perplexity metric checks.

Synthetic only (permitted by protocol): no fixture/checkpoint download,
no model-quality claim. These tests pin metric arithmetic and the
honesty invariants around G0; they do not approve G0.
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from hpsi.experimental_pipeline import ExperimentalModel, _validate_ids

PROPOSAL = ROOT / "docs" / "decisions" / "2026-12-15-g0-09-proposal.md"


def stub_model(logits):
    model = ExperimentalModel.__new__(ExperimentalModel)
    model.forward = lambda ids: np.asarray(logits, dtype=np.float64)
    return model


class TestProposalDoc(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = PROPOSAL.read_text(encoding="utf-8")

    def test_defines_every_g0_09_id_as_proposal(self):
        for item in ("T10", "T15", "T15-C1", "T17", "T18"):
            self.assertIn(f"### {item} ", self.text)
        self.assertIn("PROPOSAL, owner decision required", self.text)
        self.assertIn("not reconstructions of the historical tests", self.text)

    def test_g0_approved_only_within_stated_scope(self):
        # Historical proposal still records its own non-approval; the
        # later validation approves G0 within scope, never a general GO.
        self.assertIn("**G0 is not approved.**", self.text)
        readme = " ".join((ROOT / "README.md").read_text(
            encoding="utf-8").lower().split())
        self.assertIn("gate g0 is approved within", readme)
        self.assertIn("not a general go", readme)
        self.assertIn("no partial go is final", readme)

    def test_launch_checklist_g0_item_resolved_g1_open(self):
        checklist = (ROOT / "docs" / "launch-checklist.md").read_text(
            encoding="utf-8")
        self.assertIn("- [x] G0-09 resolved and passed", checklist)
        self.assertIn("- [ ] G2-G9, R-2/R-2a/R-2b/R-2c, B3.6", checklist)


class TestLaunchHonesty(unittest.TestCase):
    def test_readme_alpha_and_hypothesis(self):
        text = " ".join((ROOT / "README.md").read_text(
            encoding="utf-8").lower().split())
        self.assertIn("alpha / research preview", text)
        self.assertIn("approved within", text)
        self.assertIn("not a release", text)
        self.assertIn("never g0 evidence", text)

    def test_threat_model_and_disclosure_exist(self):
        threat = (ROOT / "docs" / "threat-model.md").read_text(encoding="utf-8")
        self.assertIn("Model files are untrusted input", threat)
        security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("private vulnerability reporting", security)
        self.assertIn("no security audit has been performed",
                      " ".join(security.lower().split()))


class TestSpecsIndex(unittest.TestCase):
    def test_index_lists_every_spec(self):
        index = (ROOT / "docs" / "specs-index.md").read_text(encoding="utf-8")
        specs = sorted(p.name for p in (ROOT / "specs").iterdir() if p.is_dir())
        self.assertGreater(len(specs), 300)
        for name in specs:
            self.assertIn(f"../specs/{name}/spec.md", index, name)
        self.assertIn("G0 is approved within its stated scope only", index)


class TestValidateIds(unittest.TestCase):
    def test_rejects_bad_ids(self):
        for bad in ([], [1], [[1, 2]], [1.0, 2.0], [True, False]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                _validate_ids(bad, min_len=2)
        with self.assertRaises(ValueError):  # negative would wrap embeddings
            _validate_ids([0, -1], vocab=64)
        with self.assertRaises(ValueError):
            _validate_ids([0, 64], vocab=64)
        np.testing.assert_array_equal(_validate_ids([0, 63], vocab=64), [0, 63])


class TestSyntheticPerplexity(unittest.TestCase):
    def test_uniform_logits_ppl_equals_vocab(self):
        ppl, nll = stub_model(np.zeros((5, 64))).perplexity([1, 2, 3, 4, 5])
        self.assertAlmostEqual(nll, math.log(64), places=12)
        self.assertAlmostEqual(ppl, 64.0, places=9)

    def test_shift_semantics_exact(self):
        # Row i predicts ids[i+1]; only rows 0..n-2 count, last row ignored.
        logits = np.full((3, 4), -30.0)
        logits[0, 2] = 0.0   # predicts ids[1]=2 with prob ~1
        logits[1, 0] = 0.0   # predicts ids[2]=0 with prob ~1
        logits[2, 1] = 99.0  # must not affect the metric
        ppl, nll = stub_model(logits).perplexity([0, 2, 0])
        self.assertLess(nll, 1e-9)
        self.assertAlmostEqual(ppl, 1.0, places=9)

    def test_known_probability(self):
        # Two equiprobable outcomes at each step -> ppl exactly 2.
        logits = np.array([[0.0, 0.0, -30.0], [0.0, 0.0, -30.0],
                           [0.0, 0.0, -30.0]])
        ppl, nll = stub_model(logits).perplexity([0, 1, 0])
        self.assertAlmostEqual(nll, math.log(2), places=9)
        self.assertAlmostEqual(ppl, 2.0, places=9)

    def test_rejects_unmeasurable_input(self):
        model = stub_model(np.zeros((2, 4)))
        for bad in ([1], [], [[1, 2]], [0.5, 1.5]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                model.perplexity(bad)
        with self.assertRaises(ValueError):  # NaN logits: fail closed
            stub_model([[0.0, float("nan")], [0.0, 0.0]]).perplexity([0, 1])


if __name__ == "__main__":
    unittest.main()
