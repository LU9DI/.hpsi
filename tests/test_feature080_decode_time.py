import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature080 import decode_seconds, speedup_needed

class TestDecodeTime(unittest.TestCase):
    def test_scaling(self):
        self.assertAlmostEqual(decode_seconds(100, 100, 1.4), 1.4)
        self.assertAlmostEqual(decode_seconds(50, 100, 1.4), 0.7)
        # Even shrunk to the 512MB/ctx2048/fp16 ceiling (~305M, 079),
        # decode stays above 1 s/tok: fit alone is not interactive.
        self.assertGreater(decode_seconds(305_600_000, 353_501_184, 1.404), 1.0)
        self.assertEqual(speedup_needed(0.5, 1.0), 1.0)
        self.assertAlmostEqual(speedup_needed(1.4, 5.0), 7.0)
        with self.assertRaises(ValueError):
            decode_seconds(0, 100, 1.4)
        with self.assertRaises(ValueError):
            speedup_needed(1.4, 0)

if __name__ == "__main__":
    unittest.main()
