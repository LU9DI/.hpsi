import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from hpsi.experimental_pipeline import input_fingerprint, stability_verdict
from pipeline_stability import CALIBRATIONS, EVALUATIONS


def cell(cal, ev, deg, comp=2.0, dense=0):
    return dict(calibration=cal, evaluation=ev, ppl_degradation=deg,
                compression=comp, dense_bytes=dense)


class TestStability(unittest.TestCase):
    def test_grid_pass_and_spreads(self):
        cells = [cell("a", "x", 0.01), cell("a", "y", 0.03),
                 cell("b", "x", 0.02), cell("b", "y", 0.035)]
        v = stability_verdict(cells)
        self.assertTrue(v["passed"])
        self.assertAlmostEqual(v["eval_spread"], 0.02)
        self.assertAlmostEqual(v["cal_sensitivity"], 0.01)
        self.assertAlmostEqual(v["worst_degradation"], 0.035)

    def test_each_threshold_can_fail(self):
        base = [cell("a", "x", 0.01), cell("a", "y", 0.01),
                cell("b", "x", 0.01), cell("b", "y", 0.01)]
        for bad in ([cell("a", "x", 0.06)] + base[1:],
                    [cell("a", "x", 0.01, comp=1.8)] + base[1:],
                    [cell("a", "x", 0.01, dense=8)] + base[1:]):
            self.assertFalse(stability_verdict(bad)["passed"])

    def test_inputs_distinct_and_fingerprinted(self):
        texts = {**CALIBRATIONS, **EVALUATIONS}
        self.assertEqual(len(set(texts.values())), len(texts))
        a = input_fingerprint("abc", np.array([1, 2, 3]))
        b = input_fingerprint("abd", np.array([1, 2, 4]))
        self.assertNotEqual(a["text_sha256"], b["text_sha256"])
        self.assertNotEqual(a["token_ids_sha256"], b["token_ids_sha256"])
        self.assertEqual(a["tokens"], 3)


if __name__ == "__main__":
    unittest.main()
