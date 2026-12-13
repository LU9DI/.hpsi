import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature083 import tokens_per_wh

class TestBattery(unittest.TestCase):
    def test_tokens(self):
        self.assertAlmostEqual(tokens_per_wh(21.0), 3600.0 / 21.0)
        self.assertAlmostEqual(50.0 * tokens_per_wh(21.0), 8571.4285714, places=4)
        with self.assertRaises(ValueError):
            tokens_per_wh(0)

if __name__ == "__main__":
    unittest.main()
