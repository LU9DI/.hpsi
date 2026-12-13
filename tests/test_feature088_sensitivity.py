import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature088 import sweep

class TestSensitivity(unittest.TestCase):
    def test_sweep(self):
        rows = [{"current_fits": True, "current_tokps": 0.5},
                {"current_fits": True, "current_tokps": 0.25},
                {"current_fits": False, "current_tokps": 9.0}]
        out = sweep(rows, thresholds=(0.5, 1.0))
        self.assertEqual(out["fitting_points"], 2)
        self.assertEqual(out["reach"], {"0.5": 1, "1.0": 0})
        self.assertEqual(out["speedup_to_1_tokps"], 2.0)
        with self.assertRaises(ValueError):
            sweep([{"current_fits": False, "current_tokps": 1.0}])

if __name__ == "__main__":
    unittest.main()
