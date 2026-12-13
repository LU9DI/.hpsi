import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature065 import kv_bytes
from feature066 import bytes_per_token, latency_floor_s

class TestDecodeTraffic(unittest.TestCase):
    def test_bytes_and_floor(self):
        w = 359_000_000
        self.assertEqual(bytes_per_token(2048, w), w + kv_bytes(2048))
        self.assertAlmostEqual(
            latency_floor_s(2048, w, 25),
            (w + kv_bytes(2048)) / 25e9)
        self.assertGreater(bytes_per_token(8192, w),
                           bytes_per_token(512, w))
        with self.assertRaises(ValueError):
            bytes_per_token(512, 0)
        with self.assertRaises(ValueError):
            latency_floor_s(512, w, 0)

if __name__ == "__main__":
    unittest.main()
