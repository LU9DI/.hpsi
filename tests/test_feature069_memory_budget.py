import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature069 import max_context

class TestMemoryBudget(unittest.TestCase):
    def test_solver(self):
        # 98304 B/token FP16 KV; 512MB - 359MB leaves ~1555 tokens
        self.assertEqual(max_context(512_000_000, 359_000_000), 1556)
        self.assertEqual(max_context(300_000_000, 359_000_000), 0)
        self.assertGreater(
            max_context(1024_000_000, 359_000_000, bytes_per_elem=1),
            max_context(1024_000_000, 359_000_000))
        with self.assertRaises(ValueError):
            max_context(0, 1)

if __name__ == "__main__":
    unittest.main()
