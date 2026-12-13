import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature101 import marginal
class TestMarginal(unittest.TestCase):
    def test_marginal(self):
        out = marginal(600.0, speedups=(1, 2, 5))
        self.assertEqual(out["by_speedup"]["1"]["encode_s"], 600.0)
        self.assertEqual(out["by_speedup"]["1"]["saved_by_next_1x_s"], 300.0)
        self.assertEqual(out["by_speedup"]["2"]["saved_by_next_1x_s"], 100.0)
        self.assertLess(out["by_speedup"]["5"]["saved_by_next_1x_s"], 25.0)
        with self.assertRaises(ValueError):
            marginal(0.0)
if __name__ == "__main__":
    unittest.main()
