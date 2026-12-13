import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature103 import amortization
class TestAmortization(unittest.TestCase):
    def test_amortization(self):
        out = amortization(600.0, 2.0, tokens=(100, 300))
        self.assertAlmostEqual(out["breakeven_tokens"], 300.0)
        self.assertAlmostEqual(out["by_tokens"]["100"]["encode_overhead_s_per_token"], 6.0)
        self.assertAlmostEqual(out["by_tokens"]["300"]["encode_share_of_session"], 0.5)
        with self.assertRaises(ValueError):
            amortization(0.0, 2.0)
if __name__ == "__main__":
    unittest.main()
