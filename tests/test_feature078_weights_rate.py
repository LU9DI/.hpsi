import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature076 import true_bytes_per_elem
from feature078 import max_weights_bytes_per_param

PARAMS = 353_501_184
CURRENT = 359_321_600 / PARAMS

class TestWeightsRateCeiling(unittest.TestCase):
    def test_ceiling_verdicts(self):
        # 512MB ctx2048: fp16 KV leaves no room for current rate,
        # per-token int8 KV does.
        fp16 = max_weights_bytes_per_param(512_000_000, 2048, 2.0, PARAMS)
        self.assertLess(fp16, CURRENT)
        int8 = max_weights_bytes_per_param(
            512_000_000, 2048, true_bytes_per_elem(8, 1024), PARAMS)
        self.assertGreaterEqual(int8, CURRENT)
        # Longer context or smaller budget only tightens the ceiling.
        self.assertLess(
            max_weights_bytes_per_param(512_000_000, 4096, 2.0, PARAMS),
            fp16)
        with self.assertRaises(ValueError):
            max_weights_bytes_per_param(0, 2048, 2.0, PARAMS)
        with self.assertRaises(ValueError):
            max_weights_bytes_per_param(512_000_000, 0, 2.0, PARAMS)

if __name__ == "__main__":
    unittest.main()
