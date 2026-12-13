import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature065 import kv_bytes

class TestKvContext(unittest.TestCase):
    def test_kv_bytes_per_token_and_context(self):
        self.assertEqual(kv_bytes(1), 2 * 24 * 1024 * 2)
        self.assertEqual(kv_bytes(2048), 2 * 24 * 2048 * 1024 * 2)
        self.assertEqual(kv_bytes(2048, bytes_per_elem=1), kv_bytes(2048) // 2)
        with self.assertRaises(ValueError):
            kv_bytes(0)

if __name__ == "__main__":
    unittest.main()
