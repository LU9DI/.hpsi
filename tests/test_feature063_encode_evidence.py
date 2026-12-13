import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature063 import encode_one

class TestEncodeEvidence(unittest.TestCase):
    def test_encode_small_shape(self):
        dt, rel, nbytes = encode_one((128, 256), np.random.default_rng(1))
        self.assertGreater(dt, 0)
        self.assertLess(rel, 0.2)
        self.assertGreater(nbytes, 0)

if __name__ == "__main__":
    unittest.main()
