import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature099 import grid
class TestGrid(unittest.TestCase):
    def test_grid(self):
        out = grid(400.0, 200.0, dominant_speedups=(2, 10), targets_s=(300, 150))
        self.assertEqual(out["grid"]["2"]["floor_s"], 200.0)
        self.assertEqual(out["grid"]["2"]["by_target_s"]["300"], 2.0)
        self.assertIsNone(out["grid"]["2"]["by_target_s"]["150"])
        self.assertAlmostEqual(out["grid"]["10"]["by_target_s"]["150"], 200/110)
        with self.assertRaises(ValueError):
            grid(400.0, 200.0, dominant_speedups=(0.5,))
if __name__ == "__main__":
    unittest.main()
