import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature042 import make_linears
class T(unittest.TestCase):
    def test_dense_linear_matches_numpy_with_bias(self):
        rng = np.random.default_rng(42); m, n = 300, 256
        rep = ScaledAdditiveRepresentation(
            codes=rng.integers(0, 256, (1, m, n // 2), dtype=np.uint8),
            codebooks=(rng.standard_normal((1, 256, 2)) * 0.1).astype(np.float16),
            scales=(rng.random((m, n // 128)) + 0.5).astype(np.float16),
            shape=(m, n), dim=2, group=128)
        name = 'x.weight'
        W = {'x.bias': rng.standard_normal(m).astype(np.float32)}
        lin_numpy, lin_dense = make_linears(W, {name: rep})
        x = rng.standard_normal((64, n), dtype=np.float32)
        ref, got = lin_numpy(name, x), lin_dense(name, x)
        self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-5)
        self.assertTrue(np.array_equal(ref.argmax(-1), got.argmax(-1)))
if __name__ == '__main__': unittest.main()
