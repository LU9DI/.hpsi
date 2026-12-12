import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from hpsi.codec import ScaledAdditiveRepresentation
from feature043 import make_linears
class T(unittest.TestCase):
    def test_batch1_variants_match(self):
        rng = np.random.default_rng(43); m, n = 300, 256
        rep = ScaledAdditiveRepresentation(
            codes=rng.integers(0, 256, (1, m, n // 2), dtype=np.uint8),
            codebooks=(rng.standard_normal((1, 256, 2)) * 0.1).astype(np.float16),
            scales=(rng.random((m, n // 128)) + 0.5).astype(np.float16),
            shape=(m, n), dim=2, group=128)
        W = {'x.bias': rng.standard_normal(m).astype(np.float32)}
        fns = make_linears(W, {'x.weight': rep})
        x = rng.standard_normal((1, n), dtype=np.float32)
        ref = fns['numpy']('x.weight', x)
        for k in ('native', 'dense'):
            got = fns[k]('x.weight', x)
            self.assertLess(np.linalg.norm(got - ref) / np.linalg.norm(ref),
                            1e-5, k)
            self.assertEqual(int(ref.argmax()), int(got.argmax()), k)
if __name__ == '__main__': unittest.main()
