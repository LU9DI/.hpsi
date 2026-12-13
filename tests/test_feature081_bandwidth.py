import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature081 import required_bandwidth_gb_s, resident_bytes

class TestBandwidth(unittest.TestCase):
    def test_bandwidth(self):
        self.assertAlmostEqual(required_bandwidth_gb_s(512e6, 1.0), 0.512)
        self.assertAlmostEqual(required_bandwidth_gb_s(512e6, 5.0), 2.56)
        # Resident bytes grow with context (KV) at fixed fit/rate.
        self.assertGreater(resident_bytes(300e6, 1.0, 4096, 2.0),
                           resident_bytes(300e6, 1.0, 1024, 2.0))
        with self.assertRaises(ValueError):
            required_bandwidth_gb_s(0, 1.0)
        with self.assertRaises(ValueError):
            resident_bytes(0, 1.0, 1024, 2.0)

if __name__ == "__main__":
    unittest.main()
