import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature100 import minimax
class TestMinimax(unittest.TestCase):
    def test_minimax(self):
        out = minimax(400.0, 200.0, targets_s=(300, 150))
        self.assertEqual(out["by_target_s"]["300"]["minimax_speedup"], 2.0)
        self.assertEqual(out["by_target_s"]["150"]["minimax_speedup"], 4.0)
        # Asymmetric check: sd=2, sr=4 gives 200+50=250 > 150 target,
        # while minimax 4/4 gives exactly 150.
        self.assertGreater(400/2 + 200/4, 150)
        self.assertEqual(400/4 + 200/4, 150)
        with self.assertRaises(ValueError):
            minimax(0.0, 200.0)
if __name__ == "__main__":
    unittest.main()
