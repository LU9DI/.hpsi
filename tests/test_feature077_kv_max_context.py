import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature076 import true_bytes_per_elem
from feature077 import kv_bytes_per_token, max_context

WEIGHTS = 359_000_000

class TestKvMaxContext(unittest.TestCase):
    def test_true_overhead_shrinks_context(self):
        nominal = max_context(512_000_000, WEIGHTS, 0.5)
        grouped = max_context(512_000_000, WEIGHTS,
                              true_bytes_per_elem(4, 32))
        self.assertLess(grouped, nominal * 0.92)
        int8 = max_context(512_000_000, WEIGHTS,
                           true_bytes_per_elem(8, 1024))
        self.assertGreater(int8, 2048)
        fp16 = max_context(512_000_000, WEIGHTS, 2.0)
        self.assertLess(fp16, 2048)
        self.assertEqual(max_context(300_000_000, WEIGHTS, 1.0), 0)
        with self.assertRaises(ValueError):
            kv_bytes_per_token(0)
        with self.assertRaises(ValueError):
            max_context(0, WEIGHTS, 1.0)

if __name__ == "__main__":
    unittest.main()
