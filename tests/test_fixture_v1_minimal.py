import json, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fixture_v1_minimal as fx

class FixtureV1Minimal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = fx.run_gate()
    def test_gate_passes_under_30s_offline(self):
        self.assertEqual(self.r["verdict"], "PASS-LOCAL-SYNTHETIC")
        self.assertLess(self.r["elapsed_s"], 30.0)
        self.assertTrue(self.r["offline"])
    def test_no_undue_go(self):
        self.assertFalse(self.r["final_go"]); self.assertFalse(self.r["g0_approved"])
        self.assertFalse(self.r["synthetic_is_evidence"])
        self.assertEqual(self.r["claims"]["real_ppl"], "NO-GO")
        self.assertEqual(self.r["claims"]["g9_final_go"], "NO-GO")
    def test_fixture_deterministic_pin(self):
        _, _, m1 = fx.build_fixture(); _, _, m2 = fx.build_fixture()
        self.assertEqual(m1, m2)
        self.assertEqual(m1["sha256"],
            "59a22950ae00a36eeaf51ffad74cf20db8a0b466f1d0702740e862ffc1b462d9")
        self.assertEqual(m1["weight_bytes"], 36864)
    def test_oracle_ablation_per_layer(self):
        self.assertEqual([a["layer"] for a in self.r["oracle_ablation"]],
                         list(range(6)))
        deltas = [a["delta_ppl"] for a in self.r["oracle_ablation"]]
        self.assertEqual(max(deltas), deltas[0])  # layer 0 most sensitive
    def test_budget_respected_and_beats_uniform(self):
        bits = self.r["bits_oracle_allocated"]
        self.assertEqual(sum(bits) / len(bits), self.r["avg_bits_budget"])
        self.assertNotEqual(bits, self.r["bits_uniform"])
        self.assertLess(self.r["ppl_oracle_allocated_synthetic"],
                        self.r["ppl_uniform_synthetic"])
        self.assertGreater(self.r["allocation_gain_ppl"], 0)
    def test_record_matches_gate(self):
        rec = json.loads((Path(__file__).resolve().parents[1]
                          / "docs/gates/fixture-v1-minimal.json").read_text())
        for k in ("verdict", "claims", "bits_oracle_allocated",
                  "allocation_gain_ppl", "base_ppl_synthetic"):
            self.assertEqual(rec[k], self.r[k], k)
        self.assertLess(rec["elapsed_s"], 30.0)

if __name__ == "__main__":
    unittest.main()
