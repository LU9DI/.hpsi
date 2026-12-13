import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import numpy as np
from feature072 import metrics, quantize_dequant, synth_kv
from feature074 import bytes_per_elem, outlier_split_dequant

class TestOutlierSplitKv(unittest.TestCase):
    def test_split_beats_plain_int4_at_similar_bytes(self):
        x = synth_kv(tokens=512, dim=256)
        plain = metrics(x, quantize_dequant(x, 4, axis=1))["rel_l2"]
        split = metrics(x, outlier_split_dequant(x, 4, 0.02))["rel_l2"]
        self.assertLess(split, plain)
        self.assertAlmostEqual(bytes_per_elem(4, 0.02), 0.53)
    def test_validation_and_zero(self):
        x = np.zeros((4, 64))
        self.assertTrue(np.array_equal(
            outlier_split_dequant(x, 4, 0.25), x))
        with self.assertRaises(ValueError):
            outlier_split_dequant(x, 3, 0.1)
        with self.assertRaises(ValueError):
            outlier_split_dequant(x, 4, 1.0)

if __name__ == "__main__":
    unittest.main()
