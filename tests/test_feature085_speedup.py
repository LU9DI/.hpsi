import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature085 import speedup_needed

class TestSpeedup(unittest.TestCase):
    def test_speedup(self):
        self.assertAlmostEqual(speedup_needed(719, 60), 719 / 60)
        self.assertEqual(speedup_needed(30, 60), 1.0)
        with self.assertRaises(ValueError):
            speedup_needed(0, 60)
        with self.assertRaises(ValueError):
            speedup_needed(719, 0)

if __name__ == "__main__":
    unittest.main()
