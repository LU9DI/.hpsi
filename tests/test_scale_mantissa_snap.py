"""Scale mantissa snap (alloc45 aux economy): grid, bound, identity."""
from __future__ import annotations

import unittest

try:
    import numpy as np
    from hpsi import codec
except ImportError:
    np = None


def _rep(scales):
    m, groups = scales.shape
    group, dim, stages, k = 128, 8, 2, 16
    n = groups * group
    rng = np.random.default_rng(45)
    codes = rng.integers(0, k, size=(stages, m, n // dim)).astype(np.uint8)
    codebooks = (rng.standard_normal((stages, k, dim)) * 0.1).astype(
        np.float16)
    return codec.ScaledAdditiveRepresentation(
        codes, codebooks, scales.astype(np.float16), (m, n),
        dim=dim, group=group)


@unittest.skipIf(np is None, "numpy not installed")
class ScaleMantissaSnapTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.scales = np.exp(rng.standard_normal((64, 4)) - 3.0)

    def test_grid_and_relative_bound(self):
        rep = _rep(self.scales)
        out = codec.snap_scales_mantissa(rep, keep_bits=6)
        bits = out.scales.view(np.uint16)
        self.assertTrue(((bits & 0xF) == 0).all())  # low 4 mantissa bits
        rel = np.abs(out.scales.astype(np.float32)
                     - rep.scales.astype(np.float32)) \
            / rep.scales.astype(np.float32)
        self.assertLessEqual(float(rel.max()), 2.0 ** -7 + 1e-6)
        self.assertTrue(np.array_equal(out.codes, rep.codes))
        self.assertTrue(np.array_equal(out.codebooks, rep.codebooks))
        self.assertEqual(out.artifact_bytes, rep.artifact_bytes)

    def test_keep10_identity_and_validation(self):
        rep = _rep(self.scales)
        self.assertIs(codec.snap_scales_mantissa(rep, 10), rep)
        for bad in (0, 11):
            with self.assertRaises(ValueError):
                codec.snap_scales_mantissa(rep, bad)

    def test_tiny_scale_never_becomes_zero(self):
        scales = self.scales.copy()
        scales[0, 0] = 1e-7  # subnormal fp16 territory
        rep = _rep(scales)
        out = codec.snap_scales_mantissa(rep, keep_bits=4)
        self.assertTrue((out.scales != 0).all())
        self.assertTrue(np.isfinite(out.scales).all())


@unittest.skipIf(np is None, "numpy not installed")
class CodebookMantissaSnapTests(unittest.TestCase):
    def test_grid_bound_and_untouched_codes_scales(self):
        rng = np.random.default_rng(11)
        rep = _rep(np.exp(rng.standard_normal((64, 4)) - 3.0))
        out = codec.snap_codebooks_mantissa(rep, keep_bits=7)
        bits = out.codebooks.view(np.uint16)
        on_grid = (bits & 0x7) == 0
        kept = out.codebooks == rep.codebooks  # zero/non-finite guard
        self.assertTrue((on_grid | kept).all())
        nz = rep.codebooks != 0
        rel = np.abs(out.codebooks[nz].astype(np.float32)
                     - rep.codebooks[nz].astype(np.float32)) \
            / np.abs(rep.codebooks[nz].astype(np.float32))
        self.assertLessEqual(float(rel.max()), 2.0 ** -8 + 1e-6)
        self.assertTrue(np.array_equal(out.codes, rep.codes))
        self.assertTrue(np.array_equal(out.scales, rep.scales))
        self.assertEqual(out.artifact_bytes, rep.artifact_bytes)

    def test_keep10_identity_and_validation(self):
        rng = np.random.default_rng(12)
        rep = _rep(np.exp(rng.standard_normal((64, 4)) - 3.0))
        self.assertIs(codec.snap_codebooks_mantissa(rep, 10), rep)
        for bad in (0, 11):
            with self.assertRaises(ValueError):
                codec.snap_codebooks_mantissa(rep, bad)


if __name__ == "__main__":
    unittest.main()
