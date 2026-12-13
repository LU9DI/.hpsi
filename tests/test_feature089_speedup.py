import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature089 import sweep

class TestSpeedup(unittest.TestCase):
    def test_sweep(self):
        rows = [
            {"budget_mb": 512, "context": 1024, "scheme": "fp16",
             "current_fits": True, "current_tokps": 0.5},
            {"budget_mb": 256, "context": 1024, "scheme": "int8",
             "current_fits": True, "current_tokps": 0.25},
            {"budget_mb": 128, "context": 1024, "scheme": "int4",
             "current_fits": False, "current_tokps": 9.0}]
        out = sweep(rows, speedups=(1.0, 2.0), targets=(1.0,))
        self.assertEqual(out["min_speedup_to_1_tokps"], 2.0)
        self.assertEqual(out["reach"], {"1.0": {"1.0": 0},
                                        "2.0": {"1.0": 1}})
        self.assertEqual(out["best_point"]["scheme"], "fp16")
        with self.assertRaises(ValueError):
            sweep([dict(rows[2])])

if __name__ == "__main__":
    unittest.main()
