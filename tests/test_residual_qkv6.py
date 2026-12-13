import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import residual_qkv6 as R

class TestResidualQkv6(unittest.TestCase):
    def test_residual_is_all_qkv_layers(self):
        self.assertEqual(R.RESIDUAL, [
            f"gpt_neox.layers.{i}.attention.query_key_value.weight"
            for i in range(6)])
    def test_thresholds_fixed(self):
        self.assertEqual((R.MAX_PPL_DEGRADATION, R.MIN_COMPRESSION), (0.05, 1.9))
    def test_verdict_boundaries(self):
        self.assertTrue(R.verdict(10.0, 10.49, 1.9)[1])
        self.assertFalse(R.verdict(10.0, 10.51, 2.5)[1])
        self.assertFalse(R.verdict(10.0, 10.4, 1.89)[1])

if __name__ == "__main__":
    unittest.main()

import residual_qkv6_s5 as R5
class TestResidualQkv6S5(unittest.TestCase):
    def test_same_residual_and_thresholds(self):
        self.assertEqual(R5.RESIDUAL, R.RESIDUAL)
        self.assertEqual((R5.MAX_PPL_DEGRADATION, R5.MIN_COMPRESSION), (0.05, 1.9))
