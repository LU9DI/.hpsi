import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature071 import max_kv_bytes_per_elem, required_precision

W = 359_000_000

class TestKvPrecision(unittest.TestCase):
    def test_solver(self):
        ceiling = max_kv_bytes_per_elem(512_000_000, W, 2048)
        self.assertTrue(1.0 < ceiling < 2.0)
        self.assertEqual(required_precision(512_000_000, W, 2048), "int8")
        self.assertEqual(required_precision(512_000_000, W, 4096), "int4")
        self.assertEqual(required_precision(1024_000_000, W, 2048), "fp16")
        self.assertIsNone(required_precision(400_000_000, W, 8192))
        with self.assertRaises(ValueError):
            max_kv_bytes_per_elem(0, W, 2048)

if __name__ == "__main__":
    unittest.main()
