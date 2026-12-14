"""Scaled joint BCD + entropy-constrained (RD) reassignment.

Synthetic only; no real fixture. BCD must never worsen the
moment-weighted distortion at identical rate; RD with a positive
rate weight must skew code histograms (lower empirical entropy)
while rate_weight=0 must not worsen distortion.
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
class ScaledJointRdTests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(256, 512, seed=11)
        x = codec.generate_inputs(64, 512, seed=13)
        self.moments = codec.diagonal_moments(x)
        self.rep = codec.train_scaled_additive(
            self.w, 3, group=128, moments=self.moments,
            sample_size=8192, iterations=5, init="kmeans++")

    def test_bcd_never_worse_same_rate(self):
        d0 = codec._scaled_weighted_distortion(self.w, self.rep,
                                               self.moments)
        out = codec.refine_scaled_additive_joint(
            self.w, self.rep, moments=self.moments, passes=2)
        d1 = codec._scaled_weighted_distortion(self.w, out, self.moments)
        self.assertLessEqual(d1, d0)
        self.assertLess(d1, d0)  # strict gain on synthetic greedy rep
        self.assertEqual(out.codes.shape, self.rep.codes.shape)
        self.assertEqual(out.artifact_bytes, self.rep.artifact_bytes)
        self.assertEqual(out.scales.shape, self.rep.scales.shape)

    def test_bcd_deterministic(self):
        a = codec.refine_scaled_additive_joint(
            self.w, self.rep, moments=self.moments, passes=1)
        b = codec.refine_scaled_additive_joint(
            self.w, self.rep, moments=self.moments, passes=1)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))
        self.assertTrue(np.array_equal(a.scales, b.scales))

    def test_rd_zero_weight_never_worse(self):
        d0 = codec._scaled_weighted_distortion(self.w, self.rep,
                                               self.moments)
        out = codec.rd_reassign_scaled(
            self.w, self.rep, moments=self.moments, rate_weight=0.0)
        d1 = codec._scaled_weighted_distortion(self.w, out, self.moments)
        self.assertLessEqual(d1, d0 * 1.001)
        self.assertEqual(out.artifact_bytes, self.rep.artifact_bytes)

    def test_rd_positive_weight_lowers_code_entropy(self):
        d0 = codec._scaled_weighted_distortion(self.w, self.rep,
                                               self.moments)
        # per-subvector distortion scale: mean over subvectors
        lam = 0.05 * d0 * self.rep.dim
        out = codec.rd_reassign_scaled(
            self.w, self.rep, moments=self.moments, rate_weight=lam)
        self.assertLess(_entropy_bits(out.codes),
                        _entropy_bits(self.rep.codes))
        self.assertEqual(out.codes.shape, self.rep.codes.shape)

    def test_rd_proximal_anchors_codes(self):
        d0 = codec._scaled_weighted_distortion(self.w, self.rep,
                                               self.moments)
        lam = 0.05 * d0 * self.rep.dim
        free = codec.rd_reassign_scaled(
            self.w, self.rep, moments=self.moments, rate_weight=lam)
        anchored = codec.rd_reassign_scaled(
            self.w, self.rep, moments=self.moments, rate_weight=lam,
            prox_weight=10.0 * d0 * self.rep.dim)
        changed_free = float((free.codes != self.rep.codes).mean())
        changed_anch = float((anchored.codes != self.rep.codes).mean())
        self.assertLess(changed_anch, changed_free)
        self.assertLess(changed_anch, 0.01)

    def test_rd_rejects_negative_weight(self):
        with self.assertRaises(ValueError):
            codec.rd_reassign_scaled(self.w, self.rep, rate_weight=-1.0)


if __name__ == "__main__":
    unittest.main()
