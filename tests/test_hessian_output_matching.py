"""Hessian / output-matching refinement (alloc43+ mechanisms).

Synthetic correlated inputs only; no real fixture. Output-matching
scales and affine calibration must reduce exact layer-output MSE on
the calibration inputs at identical byte counts; block-Hessian RD
must skew code histograms under a rate weight and anchor under a
proximal weight; Hessian codebook refit must reduce Hessian
distortion. Held-out gating lives in the benchmarks.
"""
from __future__ import annotations

import unittest

try:
    import numpy as np
    from hpsi import codec
except ImportError:
    np = None


def _entropy_bits(codes) -> float:
    total = 0.0
    for s in range(codes.shape[0]):
        c = np.bincount(codes[s].ravel(), minlength=256).astype(float)
        p = c[c > 0] / c.sum()
        total += float(-(p * np.log2(p)).sum()) * c.sum()
    return total


@unittest.skipIf(np is None, "numpy not installed")
class HessianOutputMatchingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(43)
        self.w = codec.generate_matrix(256, 512, seed=11)
        # Correlated calibration inputs: off-diagonal Hessian matters.
        mix = np.eye(512, dtype=np.float32)
        mix += 0.6 * np.eye(512, k=1, dtype=np.float32)
        mix += 0.4 * np.eye(512, k=8, dtype=np.float32)
        self.x = (rng.standard_normal((256, 512)).astype(np.float32)
                  @ mix.T)
        moments = codec.diagonal_moments(self.x)
        self.rep = codec.train_scaled_additive(
            self.w, 3, group=128, moments=moments,
            sample_size=8192, iterations=5, init="kmeans++")

    def test_output_matching_scales_reduce_output_mse_same_bytes(self):
        before = codec.scaled_output_mse(self.w, self.rep, self.x)
        out = codec.fit_scales_output_matching(self.w, self.rep, self.x)
        after = codec.scaled_output_mse(self.w, out, self.x)
        self.assertLess(after, before)
        self.assertEqual(out.artifact_bytes, self.rep.artifact_bytes)
        self.assertTrue(np.array_equal(out.codes, self.rep.codes))
        self.assertTrue(np.array_equal(out.codebooks,
                                       self.rep.codebooks))

    def test_affine_calibration_reduces_output_mse(self):
        bias = np.linspace(-0.1, 0.1, 256).astype(np.float32)
        alpha, beta = codec.affine_output_calibration(
            self.w, self.rep, self.x, bias, shrinkage=1.0)
        self.assertEqual(alpha.shape, (256,))
        self.assertEqual(beta.shape, (256,))
        scaled = codec.ScaledAdditiveRepresentation(
            self.rep.codes, self.rep.codebooks,
            (self.rep.scales.astype(np.float32)
             * alpha[:, None]).astype(np.float16),
            self.rep.shape, dim=self.rep.dim, group=self.rep.group)
        y = self.x @ self.w.T + bias
        yh0 = codec.scaled_additive_kernel(self.x, self.rep) + bias
        yh1 = codec.scaled_additive_kernel(self.x, scaled) + bias + beta
        self.assertLess(float(((y - yh1) ** 2).mean()),
                        float(((y - yh0) ** 2).mean()))

    def test_hessian_rd_rate_lowers_entropy_prox_anchors(self):
        d0 = codec.scaled_hessian_distortion(self.w, self.rep, self.x)
        lam = 0.05 * d0 * self.rep.dim
        free = codec.rd_reassign_scaled_hessian(
            self.w, self.rep, self.x, rate_weight=lam)
        self.assertLess(_entropy_bits(free.codes),
                        _entropy_bits(self.rep.codes))
        anchored = codec.rd_reassign_scaled_hessian(
            self.w, self.rep, self.x, rate_weight=lam,
            prox_weight=10.0 * d0 * self.rep.dim)
        self.assertLess(float((anchored.codes != self.rep.codes).mean()),
                        float((free.codes != self.rep.codes).mean()))
        self.assertEqual(free.artifact_bytes, self.rep.artifact_bytes)

    def test_hessian_rd_zero_rate_not_worse(self):
        d0 = codec.scaled_hessian_distortion(self.w, self.rep, self.x)
        out = codec.rd_reassign_scaled_hessian(
            self.w, self.rep, self.x, rate_weight=0.0)
        d1 = codec.scaled_hessian_distortion(self.w, out, self.x)
        self.assertLessEqual(d1, d0 * 1.01)

    def test_codebook_refit_hessian_reduces_distortion(self):
        d0 = codec.scaled_hessian_distortion(self.w, self.rep, self.x)
        out = codec.refine_codebooks_hessian(self.w, self.rep, self.x)
        d1 = codec.scaled_hessian_distortion(self.w, out, self.x)
        self.assertLess(d1, d0)
        self.assertEqual(out.artifact_bytes, self.rep.artifact_bytes)
        self.assertTrue(np.array_equal(out.codes, self.rep.codes))

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            codec.fit_scales_output_matching(
                self.w, self.rep, self.x[:, :256])
        with self.assertRaises(ValueError):
            codec.rd_reassign_scaled_hessian(
                self.w, self.rep, self.x, rate_weight=-1.0)
        with self.assertRaises(ValueError):
            codec.affine_output_calibration(
                self.w, self.rep, self.x, np.zeros(3, np.float32),
                shrinkage=2.0)


if __name__ == "__main__":
    unittest.main()
