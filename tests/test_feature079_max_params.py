import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature076 import true_bytes_per_elem
from feature079 import max_params, required_rate_cut

PARAMS = 353_501_184
CURRENT = 359_321_600 / PARAMS

class TestMaxParams(unittest.TestCase):
    def test_verdicts(self):
        # 512MB ctx2048 fp16 KV: current model too big; int8 KV fits.
        self.assertLess(max_params(512_000_000, 2048, 2.0, CURRENT), PARAMS)
        self.assertGreaterEqual(
            max_params(512_000_000, 2048, true_bytes_per_elem(8, 1024),
                       CURRENT), PARAMS)
        self.assertEqual(required_rate_cut(CURRENT, CURRENT), 0.0)
        self.assertAlmostEqual(required_rate_cut(CURRENT / 2, CURRENT), 0.5)
        with self.assertRaises(ValueError):
            max_params(512_000_000, 2048, 2.0, 0)
        with self.assertRaises(ValueError):
            required_rate_cut(1.0, 0)

if __name__ == "__main__":
    unittest.main()
