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

    def test_exact_published_values_and_verdict(self):
        """Post-429 reinforcement: pin exact values, not only
        arithmetic, so any edit to the evidence or verdict fails CI.
        Formal verdict: G9 NOT_APPROVED, FINAL_GO BLOCKED; only the
        owner (Lucas) can approve GO."""
        d = json.loads(RESULT.read_text())
        self.assertEqual(d["schema"],
                         "hpsi.lazy_loader_rss_subprocess.v1")
        self.assertEqual(d["container"]["name"],
                         "hpsi-predictive-alloc34.hpsi")
        self.assertEqual(d["container"]["bytes"], 114584508)
        self.assertEqual(d["container"]["payload_bytes"], 114542348)
        self.assertEqual(d["container"]["tensors"], 131)
        self.assertEqual(d["container"]["blocks"], 545)
        self.assertEqual(
            d["container"]["sha256"],
            "c4f11a1e2fbf490a43e8f06fcc5bb7a065b28ff398cb4b43015b8"
            "fb18111d67f")
        self.assertEqual(d["baseline_eager_rss_current_bytes"],
                         [135618560, 135790592])
        self.assertEqual(d["lazy_rss_current_bytes"],
                         [28766208, 28766208])
        self.assertEqual(d["rss_diff_saving_bytes"],
                         [106852352, 107024384])
        self.assertEqual(d["budget_bytes"], 7158896)
        self.assertEqual(d["lazy_peak_resident_bytes"], 7158848)
        self.assertEqual(d["dense_reconstructed_bytes"], 0)
        self.assertEqual(
            d["output_sha256"],
            "1c40621a5d260007d7b730efac02681f973d106cfb31178b0d686"
            "166e0305e5d")
        payload = d["container"]["payload_bytes"]
        for i, run in enumerate(d["runs"]):
            self.assertEqual(run["eager"]["rss_current_bytes"],
                             d["baseline_eager_rss_current_bytes"][i])
            self.assertEqual(run["lazy"]["rss_current_bytes"],
                             d["lazy_rss_current_bytes"][i])
            self.assertEqual(run["rss_saving_bytes"],
                             d["rss_diff_saving_bytes"][i])
            self.assertAlmostEqual(
                d["rss_saving_fraction_of_payload"][i],
                d["rss_diff_saving_bytes"][i] / payload, places=12)
            self.assertEqual(run["lazy"]["peak_resident_bytes"],
                             d["lazy_peak_resident_bytes"])
            self.assertEqual(run["eager"]["dense_reconstructed_bytes"],
                             0)
            self.assertEqual(run["lazy"]["dense_reconstructed_bytes"],
                             0)
            self.assertTrue(run["hash_identical"])
        self.assertEqual(d["g9"], "NOT_APPROVED")
        self.assertEqual(d["final_go"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
