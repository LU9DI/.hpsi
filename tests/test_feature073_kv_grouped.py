import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import numpy as np
from feature072 import metrics, quantize_dequant, synth_kv
from feature073 import bytes_per_elem, grouped_quantize_dequant

class TestGroupedKv(unittest.TestCase):
    def test_grouping_does_not_rescue_int4_here(self):
        # Measured negative result: outlier channels dominate their
        # groups, so grouped int4 is no better than per-token int4
        # on this synthetic tensor (full-size rel L2 0.16 vs 0.15).
        x = synth_kv(tokens=512, dim=256)
        plain = metrics(x, quantize_dequant(x, 4, axis=1))["rel_l2"]
        grouped = metrics(x, grouped_quantize_dequant(x, 4, 32))["rel_l2"]
        self.assertGreater(grouped, plain * 0.8)
    def test_scale_overhead_and_validation(self):
        self.assertAlmostEqual(bytes_per_elem(4, 128), 0.515625)
        x = np.zeros((4, 64))
        self.assertTrue(np.array_equal(
            grouped_quantize_dequant(x, 4, 32), x))
        with self.assertRaises(ValueError):
            grouped_quantize_dequant(x, 4, 48)
        with self.assertRaises(ValueError):
            grouped_quantize_dequant(x, 3, 32)

if __name__ == "__main__":
    unittest.main()
