import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature092 import sweep
class TestEncodeSpeedup(unittest.TestCase):
    def test_sweep(self):
        out = sweep(600.0, targets=(60.0, 300.0))
        self.assertEqual(out["min_speedup_by_target_s"],
                         {"60.0": 10.0, "300.0": 2.0})
        with self.assertRaises(ValueError):
            sweep(0)
if __name__ == "__main__":
    unittest.main()
