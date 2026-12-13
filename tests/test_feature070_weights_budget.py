import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature070 import max_weights

class TestWeightsBudget(unittest.TestCase):
    def test_solver(self):
        # ctx2048 FP16 KV = 201,326,592 B; 512MB leaves ~311MB
        self.assertEqual(max_weights(512_000_000, 2048), 310_673_408)
        self.assertLess(max_weights(512_000_000, 2048), 359_000_000)
        self.assertGreater(
            max_weights(512_000_000, 2048, bytes_per_elem=1),
            max_weights(512_000_000, 2048))
        self.assertEqual(max_weights(100_000_000, 8192), 0)
        with self.assertRaises(ValueError):
            max_weights(0, 2048)

if __name__ == "__main__":
    unittest.main()
