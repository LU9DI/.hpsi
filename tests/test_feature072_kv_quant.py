import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import numpy as np
from feature072 import metrics, quantize_dequant, synth_kv

class TestKvQuant(unittest.TestCase):
    def test_int8_preserves_better_than_int4(self):
        x = synth_kv(tokens=256, dim=128)
        m8 = metrics(x, quantize_dequant(x, 8, axis=1))
        m4 = metrics(x, quantize_dequant(x, 4, axis=1))
        self.assertLess(m8["rel_l2"], 0.02)
        self.assertLess(m8["rel_l2"], m4["rel_l2"])
        self.assertGreater(m8["cosine"], 0.999)
    def test_zero_tensor_exact_and_bad_bits(self):
        x = np.zeros((4, 8))
        self.assertTrue(np.array_equal(quantize_dequant(x, 8, axis=1), x))
        with self.assertRaises(ValueError):
            quantize_dequant(x, 3, axis=1)

if __name__ == "__main__":
    unittest.main()
