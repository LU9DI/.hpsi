"""Feature 062: G0 evidence pack helpers (synthetic, G0 NOT approved)."""
import sys, unittest
from pathlib import Path
from unittest import mock
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
import feature062
from hpsi.codec import scaled_additive_lookup_kernel

class G0Pack(unittest.TestCase):
    def test_one_layer_stack_runs_and_matches_numpy(self):
        rng = np.random.default_rng(62)
        with mock.patch.object(feature062, 'LAYERS', 1):
            stack = feature062.build(rng)
        self.assertEqual(len(stack), 6)
        shape, rep, native, dense = stack[0]
        x = rng.standard_normal((2, shape[1]), dtype=np.float32)
        ref = scaled_additive_lookup_kernel(x, rep)
        for fn in (native, dense):
            rel = np.linalg.norm(fn(x) - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 1e-4)
        self.assertGreater(feature062.run_stack(stack, 1, rng), 0)
        self.assertGreater(feature062.run_stack(stack, 16, rng), 0)

if __name__ == '__main__':
    unittest.main()
