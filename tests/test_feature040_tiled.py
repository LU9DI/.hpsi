import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from hpsi.codec import ScaledAdditiveRepresentation, scaled_additive_lookup_kernel
from feature040 import NativeTiled
class T(unittest.TestCase):
    def test_matches_numpy(self):
        rng = np.random.default_rng(40)
        for stages, dim, group, shape in [(1,2,128,(64,256)),(2,2,64,(33,128)),(2,4,128,(17,256))]:
            m, n = shape; G = n//dim
            rep = ScaledAdditiveRepresentation(
                codes=rng.integers(0,256,(stages,m,G),dtype=np.uint8),
                codebooks=(rng.standard_normal((stages,256,dim))*0.1).astype(np.float16),
                scales=(rng.random((m,n//group))+0.5).astype(np.float16),
                shape=shape, dim=dim, group=group)
            nat = NativeTiled(rep)
            for batch in (1, 3, 8, 9, 17):  # tile edges included
                x = rng.standard_normal((batch,n),dtype=np.float32)
                ref = scaled_additive_lookup_kernel(x, rep)
                rel = np.linalg.norm(nat(x)-ref)/np.linalg.norm(ref)
                self.assertLess(rel, 1e-5, (shape, batch))
if __name__ == '__main__': unittest.main()
