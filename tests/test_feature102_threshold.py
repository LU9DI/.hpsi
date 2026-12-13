import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature102 import threshold
class TestThreshold(unittest.TestCase):
    def test_threshold(self):
        # total=600, eps=100: s(s+1)>=6 -> s=2 exactly
        out = threshold(600.0, epsilons=(100.0, 10.0))
        self.assertAlmostEqual(out["by_epsilon_s"]["100.0"]["min_speedup"], 2.0)
        self.assertAlmostEqual(out["by_epsilon_s"]["100.0"]["encode_s_at_threshold"], 300.0)
        s = out["by_epsilon_s"]["10.0"]["min_speedup"]
        self.assertLessEqual(600.0 / (s * (s + 1)), 10.0 + 1e-9)
        with self.assertRaises(ValueError):
            threshold(0.0)
if __name__ == "__main__":
    unittest.main()
