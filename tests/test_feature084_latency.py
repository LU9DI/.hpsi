import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature084 import answer_seconds

class TestLatency(unittest.TestCase):
    def test_seconds(self):
        self.assertAlmostEqual(answer_seconds(1.4, 512), 716.8)
        with self.assertRaises(ValueError):
            answer_seconds(0, 512)
        with self.assertRaises(ValueError):
            answer_seconds(1.4, 0)

if __name__ == "__main__":
    unittest.main()
