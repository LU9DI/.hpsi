import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature093 import sweep
class TestEncodeTime(unittest.TestCase):
    def test_sweep(self):
        self.assertEqual(sweep(600.0, factors=(2.0, 10.0))["encode_s_at_speedup"],
                         {"2.0": 300.0, "10.0": 60.0})
        with self.assertRaises(ValueError):
            sweep(0)
if __name__ == "__main__":
    unittest.main()
