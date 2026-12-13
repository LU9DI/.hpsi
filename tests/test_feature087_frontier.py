import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature087 import verdict

class TestFrontier(unittest.TestCase):
    def test_verdict(self):
        self.assertEqual(verdict(True, 1.0), "fits_and_rate")
        self.assertEqual(verdict(True, 0.71), "fits_only")
        self.assertEqual(verdict(False, 5.0), "does_not_fit")
        with self.assertRaises(ValueError):
            verdict(True, 0)

if __name__ == "__main__":
    unittest.main()
