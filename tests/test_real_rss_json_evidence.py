"""Pin committed real-container RSS evidence (2026-12-17).

The real container stays outside Git, so CI cannot rerun the #143
bench on it; this test pins the published JSON's internal arithmetic
(baseline - lazy = diff, gate legs, identical output hash) so the
numbers cannot silently drift. No G9/GO claim.
"""
import json
import unittest
from pathlib import Path

RESULT = (Path(__file__).resolve().parent.parent / "benchmarks"
          / "results"
          / "lazy_loader_rss_subprocess_real_2026-12-17.json")


class TestRealRssJsonEvidence(unittest.TestCase):
    def test_arithmetic_and_gate_legs(self):
        d = json.loads(RESULT.read_text())
        payload = d["container"]["payload_bytes"]
        self.assertEqual(d["budget_bytes"], payload // 16)
        self.assertLessEqual(d["lazy_peak_resident_bytes"],
                             d["budget_bytes"])
        self.assertEqual(d["dense_reconstructed_bytes"], 0)
        self.assertTrue(d["hash_identical_eager_vs_lazy"])
        self.assertEqual(len(d["runs"]), 2)
        for i, run in enumerate(d["runs"]):
            self.assertTrue(run["gate_pass"])
            self.assertEqual(run["eager"]["sha256"],
                             run["lazy"]["sha256"])
            self.assertEqual(run["eager"]["sha256"],
                             d["output_sha256"])
            diff = (d["baseline_eager_rss_current_bytes"][i]
                    - d["lazy_rss_current_bytes"][i])
            self.assertEqual(diff, d["rss_diff_saving_bytes"][i])
            self.assertGreaterEqual(diff, payload // 4)
        self.assertEqual(d["g9"], "NOT_APPROVED")
        self.assertEqual(d["final_go"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
