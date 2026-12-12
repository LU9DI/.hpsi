import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature044 import choose, make_hybrid
class T(unittest.TestCase):
    def test_choose(self):
        self.assertEqual(choose(1), 'native')
        for b in (2, 8, 16, 64): self.assertEqual(choose(b), 'dense')
    def test_hybrid_matches_numpy_both_paths(self):
        rng = np.random.default_rng(44); m, n = 300, 256
        rep = ScaledAdditiveRepresentation(
            codes=rng.integers(0, 256, (1, m, n // 2), dtype=np.uint8),
            codebooks=(rng.standard_normal((1, 256, 2)) * 0.1).astype(np.float16),
            scales=(rng.random((m, n // 128)) + 0.5).astype(np.float16),
            shape=(m, n), dim=2, group=128)
        W = {'x.bias': rng.standard_normal(m).astype(np.float32)}
        lin = make_hybrid(W, {'x.weight': rep})
        for batch in (1, 16):
            x = rng.standard_normal((batch, n), dtype=np.float32)
            ref = scaled_additive_lookup_kernel(x, rep) + W['x.bias']
            got = lin('x.weight', x)
            self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref), 1e-5, batch)
if __name__ == '__main__': unittest.main()
