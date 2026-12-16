"""alloc81-83 pre-registration logic + recorded alloc80 verdict.

No model fixture needed: thresholds/selection are pure functions and
the alloc78-80 results are recorded JSON in benchmarks/results/.
"""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
spec = importlib.util.spec_from_file_location(
    "alloc81_83", ROOT / "benchmarks" / "alloc81_83.py")
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def recorded(cycle):
    return json.loads((ROOT / "benchmarks" / "results"
                       / f"predictive_alloc{cycle}.json").read_text())


class TestAlloc8183(unittest.TestCase):
    def test_threshold_is_alloc79_best(self):
        best = min(v["cal_b"]["delta_vs_base"]
                   for v in recorded(79)["variants"].values()
                   if v["eligible"])
        self.assertEqual(A.ALLOC79_DELTA, best)

    def test_recorded_alloc80_failed_on_slice_and_spread(self):
        d = recorded(80)
        self.assertEqual(d["verdict"], "FALHOU")
        self.assertFalse(d["g0_approved"])
        degs = [s["degradation"] for s in d["slices"].values()]
        checks = A.slice_checks(degs, d["pooled_degradation"])
        self.assertEqual(checks, dict(each_slice_ppl_ok=False,
                                      pooled_ppl_ok=True,
                                      spread_ok=False))
        self.assertGreaterEqual(d["compression"], A.MIN_COMP)

    def test_select_candidate_strict_and_eligible_only(self):
        with tempfile.TemporaryDirectory() as td:
            for cyc, variants in (
                    (81, {"a": {"eligible": True, "cal_b": {
                        "delta_vs_base": A.ALLOC79_DELTA}},
                          "b": {"eligible": False, "cal_b": {
                              "delta_vs_base": -0.05}}}),
                    (82, {"c": {"eligible": True, "cal_b": {
                        "delta_vs_base": -0.02}}})):
                Path(td, f"predictive_alloc{cyc}.json").write_text(
                    json.dumps({"variants": variants}))
            sel, _ = A.select_candidate(results_dir=td)
            self.assertEqual(sel, (-0.02, "c"))

    def test_fresh_slices_distinct_from_burned(self):
        from alloc78_80 import EVAL_T, EVAL_U
        self.assertNotIn(A.EVAL_V, (EVAL_T, EVAL_U))
        self.assertNotIn(A.EVAL_W, (EVAL_T, EVAL_U, A.EVAL_V))


if __name__ == "__main__":
    unittest.main()
