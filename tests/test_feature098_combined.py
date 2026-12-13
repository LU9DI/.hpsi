import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature098 import combined
class TestCombined(unittest.TestCase):
    def test_combined(self):
        out = combined(400.0, 200.0, 2.0, targets_s=(300, 150))
        self.assertEqual(out["floor_s"], 200.0)
        self.assertEqual(out["by_target_s"]["300"]["required_rest_speedup"], 2.0)
        self.assertIsNone(out["by_target_s"]["150"]["required_rest_speedup"])
        with self.assertRaises(ValueError):
            combined(400.0, 200.0, 0.5)
if __name__ == "__main__":
    unittest.main()
