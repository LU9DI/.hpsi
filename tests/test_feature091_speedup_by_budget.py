import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature091 import sweep

class TestSpeedupByBudget(unittest.TestCase):
    def test_sweep(self):
        out = sweep({"512": 0.5, "128": 0.25}, targets=(1.0, 5.0))
        self.assertEqual(out["budgets_mb"], [128, 512])
        self.assertEqual(out["min_speedup_by_budget_target"]["512"],
                         {"1.0": 2.0, "5.0": 10.0})
        self.assertEqual(out["min_speedup_by_budget_target"]["128"],
                         {"1.0": 4.0, "5.0": 20.0})
        with self.assertRaises(ValueError):
            sweep({})

if __name__ == "__main__":
    unittest.main()
