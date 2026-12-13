import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from feature045 import make_rep
from feature064 import row_decode

class TestEmbeddingHead(unittest.TestCase):
    def test_row_decode_shape_and_finite(self):
        rep = make_rep((64, 128), np.random.default_rng(2))
        vec = row_decode(rep, 3)
        self.assertEqual(vec.shape, (128,))
        self.assertTrue(np.all(np.isfinite(vec)))

if __name__ == "__main__":
    unittest.main()
