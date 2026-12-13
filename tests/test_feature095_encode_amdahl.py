import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature095 import sweep
class TestEncodeAmdahl(unittest.TestCase):
    def test_sweep(self):
        out = sweep(100.0, 0.5, speedups=(2,))
        self.assertEqual(out["by_dominant_speedup"]["2"]["encode_s"], 75.0)
        self.assertEqual(out["amdahl_limit_speedup"], 2.0)
        self.assertEqual(out["amdahl_limit_encode_s"], 50.0)
        with self.assertRaises(ValueError):
            sweep(100.0, 1.0)
if __name__ == "__main__":
    unittest.main()
