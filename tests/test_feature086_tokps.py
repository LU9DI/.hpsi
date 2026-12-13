import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature086 import required_tokps

class TestTokps(unittest.TestCase):
    def test_required(self):
        current, required = required_tokps(719, 60)
        self.assertAlmostEqual(current, 512 / 719)
        self.assertAlmostEqual(required, 512 / 60)
        with self.assertRaises(ValueError):
            required_tokps(0, 60)
        with self.assertRaises(ValueError):
            required_tokps(719, 0)

if __name__ == "__main__":
    unittest.main()
