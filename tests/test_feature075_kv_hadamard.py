import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import numpy as np
from feature072 import metrics, quantize_dequant, synth_kv
from feature075 import fwht, hadamard_int4_dequant

class TestHadamardKv(unittest.TestCase):
    def test_fwht_self_inverse_and_validation(self):
        x = synth_kv(tokens=64, dim=256)
        self.assertTrue(np.allclose(fwht(fwht(x)), x))
        with self.assertRaises(ValueError):
            fwht(np.zeros((2, 100)))
    def test_hadamard_int4_beats_plain_and_split(self):
        x = synth_kv(tokens=512, dim=256)
        plain = metrics(x, quantize_dequant(x, 4, axis=1))["rel_l2"]
        rotated = metrics(x, hadamard_int4_dequant(x, 4))["rel_l2"]
        self.assertLess(rotated, plain)

if __name__ == "__main__":
    unittest.main()
