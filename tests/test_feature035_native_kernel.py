"""Feature 035: native batch=1 additive lookup (research kernel).

Compiles benchmarks/native_batch1_kernel.c with the system cc into
a temp dir; skipped when no compiler is available. Correctness is
against the production NumPy lookup kernel on the identical
representation (same codes/codebooks/rate, no format change).
"""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from hpsi import codec
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent.parent


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "feature035", ROOT / "benchmarks" / "feature035.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipIf(np is None, "NumPy not installed")
@unittest.skipIf(shutil.which("cc") is None, "no C compiler")
class NativeBatch1KernelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.lib, cls.flags = cls.bench.build_native(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _rep(self, m, n, stages, dim=8, k=256, seed=11):
        rng = np.random.default_rng(seed)
        codes = rng.integers(0, k, (stages, m, n // dim), dtype=np.uint8)
        codebooks = (rng.standard_normal((stages, k, dim))
                     * 0.05).astype(np.float16)
        rep = codec.AdditiveRepresentation(
            codes=codes, codebooks=codebooks, shape=(m, n), dim=dim)
        x = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
        return rep, x

    def test_matches_numpy_lookup(self):
        for m, n, stages in [(64, 128, 2), (512, 2048, 4),
                             (2048, 512, 2)]:
            rep, x = self._rep(m, n, stages)
            got = self.bench.native_batch1(self.lib, rep, x)
            ref = codec.additive_lookup_kernel(x, rep)[0]
            self.assertEqual(got.shape, (m,))
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    def test_dim4_and_small_k(self):
        rep, x = self._rep(32, 64, 3, dim=4, k=16)
        got = self.bench.native_batch1(self.lib, rep, x)
        ref = codec.additive_lookup_kernel(x, rep)[0]
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    def test_fp16_subnormal_and_zero_centers(self):
        codes = np.zeros((1, 2, 1), dtype=np.uint8)
        codebooks = np.array(
            [[[0.0] * 8, [np.float16(6e-8)] * 8]],
            dtype=np.float16)  # K=2: zero center, subnormal center
        codes[0, 1, 0] = 1
        rep = codec.AdditiveRepresentation(
            codes=codes, codebooks=codebooks, shape=(2, 8), dim=8)
        x = np.ones((1, 8), dtype=np.float32)
        got = self.bench.native_batch1(self.lib, rep, x)
        ref = codec.additive_lookup_kernel(x, rep)[0]
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-9)
        self.assertEqual(got[0], 0.0)
        self.assertGreater(got[1], 0.0)

    def test_rejects_bad_input(self):
        rep, x = self._rep(16, 64, 2)
        with self.assertRaises(ValueError):
            self.bench.native_batch1(self.lib, rep, x.astype(np.float64))
        with self.assertRaises(ValueError):
            self.bench.native_batch1(
                self.lib, rep, np.vstack([x, x]))  # batch != 1
        bad = x.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.bench.native_batch1(self.lib, rep, bad)

    def test_c_rejects_invalid_args(self):
        fn = self.lib.hpsi_additive_lookup_batch1
        self.assertNotEqual(fn(None, None, None, None, 1, 1, 1, 256, 8), 0)


if __name__ == "__main__":
    unittest.main()
