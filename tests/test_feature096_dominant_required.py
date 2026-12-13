import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature096 import required
class TestDominantRequired(unittest.TestCase):
    def test_required(self):
        out = required(100.0, 0.5, targets_s=(75, 50, 40))
        self.assertEqual(out["amdahl_floor_encode_s"], 50.0)
        self.assertEqual(
            out["by_target_s"]["75"]["required_dominant_speedup"], 2.0)
        self.assertFalse(out["by_target_s"]["50"]["feasible"])
        self.assertFalse(out["by_target_s"]["40"]["feasible"])
        with self.assertRaises(ValueError):
            required(100.0, 0.5, targets_s=(100,))
if __name__ == "__main__":
    unittest.main()
