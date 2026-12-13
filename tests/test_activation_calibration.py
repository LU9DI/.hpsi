"""Feature 009: activation-aware calibration (diagonal moments).

Origem: inventário de ideias (calibração ciente de ativações, spec
própria). Tudo sintético: escalas por coluna heterogêneas, momentos
só do split de calibração, erro no held-out disjunto.
"""

from __future__ import annotations

import unittest
import warnings

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class ActivationCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.m = self.n = 256
        self.w = codec.generate_matrix(self.m, self.n, seed=7)
        rng = np.random.default_rng(1)
        # Escalas de ativação heterogêneas por coluna (sintético).
        self.scales = np.exp(
            rng.standard_normal(self.n) * 1.0).astype(np.float32)
        self.x_cal = (rng.standard_normal((256, self.n), dtype=np.float32)
                      * self.scales)
        self.x_held = (rng.standard_normal((256, self.n), dtype=np.float32)
                       * self.scales)

    def _rel_l2(self, rep) -> float:
        y = codec.codebook_lookup_kernel(self.x_held, rep)
        y_ref = self.x_held @ self.w.T
        return float(np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref))

    def test_weighted_beats_plain_held_out_same_rate(self):
        moments = codec.diagonal_moments(self.x_cal)
        cb_w = codec.train_codebook_weighted(
            self.w, moments, dim=4, sample_size=16384, iterations=15)
        rep_w = codec.encode_codebook_weighted(self.w, cb_w, moments, dim=4)
        cb = codec.train_codebook(
            self.w, dim=4, sample_size=16384, iterations=15)
        rep = codec.encode_codebook(self.w, cb, dim=4)
        self.assertEqual(rep_w.codes.nbytes, rep.codes.nbytes)
        self.assertEqual(rep_w.codebook.nbytes, rep.codebook.nbytes)
        self.assertLess(self._rel_l2(rep_w), self._rel_l2(rep))

    def test_moments_normalised_and_scale_invariant(self):
        moments = codec.diagonal_moments(self.x_cal)
        self.assertAlmostEqual(float(moments.mean()), 1.0, places=12)
        scaled = codec.diagonal_moments(self.x_cal * 10.0)
        np.testing.assert_allclose(moments, scaled, rtol=1e-6)

    def test_uniform_moments_approx_plain(self):
        ones = np.ones(self.n, dtype=np.float64)
        cb_w = codec.train_codebook_weighted(
            self.w, ones, dim=4, sample_size=16384, iterations=15)
        rep_w = codec.encode_codebook_weighted(self.w, cb_w, ones, dim=4)
        cb = codec.train_codebook(
            self.w, dim=4, sample_size=16384, iterations=15)
        rep = codec.encode_codebook(self.w, cb, dim=4)
        mse = lambda r: float(
            ((codec.decode_codebook_reference(r) - self.w) ** 2).mean())
        self.assertAlmostEqual(mse(rep_w), mse(rep), delta=mse(rep) * 0.05)

    def test_deterministic(self):
        moments = codec.diagonal_moments(self.x_cal)
        a = codec.train_codebook_weighted(
            self.w, moments, dim=4, sample_size=4096, iterations=5)
        b = codec.train_codebook_weighted(
            self.w, moments, dim=4, sample_size=4096, iterations=5)
        self.assertTrue(np.array_equal(a, b))

    def test_zero_moment_column_allowed(self):
        moments = codec.diagonal_moments(self.x_cal)
        moments[:8] = 0.0
        cb = codec.train_codebook_weighted(
            self.w, moments, dim=4, sample_size=4096, iterations=3)
        rep = codec.encode_codebook_weighted(self.w, cb, moments, dim=4)
        self.assertEqual(rep.codes.shape, (self.m, self.n // 4))

    def test_weighted_additive_beats_plain_held_out(self):
        moments = codec.diagonal_moments(self.x_cal)
        cb_w = codec.train_additive_codebooks_weighted(
            self.w, moments, stages=2, sample_size=8192, iterations=8)
        rep_w = codec.encode_additive_weighted(self.w, cb_w, moments)
        cb = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=8192, iterations=8)
        rep = codec.encode_additive(self.w, cb)
        self.assertEqual(rep_w.codes.nbytes, rep.codes.nbytes)
        y_ref = self.x_held @ self.w.T
        rel = lambda r: float(
            np.linalg.norm(
                codec.additive_lookup_kernel(self.x_held, r) - y_ref)
            / np.linalg.norm(y_ref))
        self.assertLess(rel(rep_w), rel(rep))

    def test_weighted_joint_never_worse_weighted_distortion(self):
        moments = codec.diagonal_moments(self.x_cal)
        cb_w = codec.train_additive_codebooks_weighted(
            self.w, moments, stages=2, sample_size=8192, iterations=8)
        greedy = codec.encode_additive_weighted(self.w, cb_w, moments)
        joint = codec.refine_additive_joint(
            self.w, greedy, passes=3, moments=moments)
        dist = lambda r: codec._additive_weighted_distortion(
            self.w, r, moments)
        self.assertLessEqual(dist(joint), dist(greedy))
        self.assertEqual(joint.codes.nbytes, greedy.codes.nbytes)
        y_ref = self.x_held @ self.w.T
        rel = lambda r: float(
            np.linalg.norm(
                codec.additive_lookup_kernel(self.x_held, r) - y_ref)
            / np.linalg.norm(y_ref))
        self.assertLessEqual(rel(joint), rel(greedy) * 1.02)

    def test_weighted_int_beats_plain_held_out(self):
        moments = codec.diagonal_moments(self.x_cal)
        y_ref = self.x_held @ self.w.T
        rel = lambda r: float(
            np.linalg.norm(codec.int_kernel(self.x_held, r) - y_ref)
            / np.linalg.norm(y_ref))
        for bits in (2, 4):
            plain = codec.quantize_int(self.w, bits)
            weighted = codec.quantize_int_weighted(self.w, bits, moments)
            self.assertEqual(weighted.packed.nbytes, plain.packed.nbytes)
            self.assertEqual(weighted.scales.nbytes, plain.scales.nbytes)
            self.assertLess(rel(weighted), rel(plain))

    def test_weighted_group_scales(self):
        moments = codec.diagonal_moments(self.x_cal)
        cb = codec.train_codebook_weighted(
            self.w, moments, dim=4, sample_size=8192, iterations=8)
        rep = codec.encode_codebook_weighted(self.w, cb, moments, dim=4)
        plain = codec.fit_group_scales(self.w, rep, group=128)
        weighted = codec.fit_group_scales(
            self.w, rep, group=128, moments=moments)
        self.assertEqual(weighted.scales.nbytes, plain.scales.nbytes)
        col = moments.astype(np.float64)
        dist = lambda r: float(
            (col * (codec.decode_scaled_reference(r) - self.w) ** 2).mean())
        self.assertLessEqual(dist(weighted), dist(plain) * 1.001)

    def test_weighted_normalize_groups(self):
        moments = codec.diagonal_moments(self.x_cal)
        plain = codec.normalize_groups(self.w, group=128)
        weighted = codec.normalize_groups(
            self.w, group=128, moments=moments)
        self.assertEqual(weighted.shape, plain.shape)
        self.assertTrue(np.isfinite(weighted).all())
        # RMS ponderado por grupo da saída = 1 (grupos não-zero)
        col = moments.astype(np.float64).reshape(-1, 128)
        grouped = weighted.reshape(self.m, -1, 128).astype(np.float64)
        wrms = np.sqrt((col * grouped ** 2).sum(axis=2)
                       / col.sum(axis=1))
        np.testing.assert_allclose(wrms, 1.0, rtol=1e-5)

    def test_validation(self):
        with self.assertRaises(ValueError):
            codec.diagonal_moments(np.zeros((4, self.n), dtype=np.float32))
        with self.assertRaises(ValueError):
            codec.diagonal_moments(np.full((4, self.n), np.nan, dtype=np.float32))
        with self.assertRaises(ValueError):
            codec.diagonal_moments(np.array([[1e200, 1.0]]))
        # Tiny finite inputs square to 0 (underflow), not all-zero:
        # scale-invariant moments must still be recovered.
        tiny = codec.diagonal_moments(np.array([[1e-200, 2e-200]]))
        np.testing.assert_allclose(tiny, [0.4, 1.6], rtol=1e-12)
        # Finite float64 moments outside float32 range must fail
        # closed, not cast to all-zero / inf weights (053).
        with self.assertRaises(ValueError):
            codec._check_moments(np.array([1e-320, 1e-320]), 2)
        with self.assertRaises(ValueError):
            codec._check_moments(np.array([1e300, 1.0]), 2)
        # Partial underflow: one positive column cast to 0 (054).
        with self.assertRaises(ValueError):
            codec._check_moments(np.array([1.0, 1e-320]), 2)
        # Non-zero column whose square underflows beside a normal
        # column must fail closed, not get zero weight (055).
        with self.assertRaises(ValueError):
            codec.diagonal_moments(np.array([[1.0, 1e-200], [1.0, 1e-200]]))
        # Non-zero column underflowing only after mean normalisation
        # must fail closed too (056).
        with self.assertRaises(ValueError):
            codec.diagonal_moments(np.array([[1e154, 1e-10]]))
        # A genuinely zero column stays allowed (weight 0 by data).
        zero_col = codec.diagonal_moments(np.array([[1.0, 0.0], [3.0, 0.0]]))
        np.testing.assert_allclose(zero_col, [2.0, 0.0])
        good = codec.diagonal_moments(self.x_cal)
        for bad in (np.ones(self.n + 1), -good, np.zeros(self.n),
                    np.full(self.n, np.inf)):
            with self.assertRaises(ValueError):
                codec.train_codebook_weighted(self.w, bad, dim=4)
            cb = codec.train_codebook(self.w, dim=4, sample_size=1024,
                                      iterations=1)
            with self.assertRaises(ValueError):
                codec.encode_codebook_weighted(self.w, cb, bad, dim=4)


if __name__ == "__main__":
    unittest.main()


class BroadcastLabelsTest(unittest.TestCase):
    def test_dim2_labels_match_matmul_reference(self):
        rng = np.random.default_rng(7)
        sub = rng.standard_normal((5000, 2)).astype(np.float32)
        centers = rng.standard_normal((256, 2)).astype(np.float32)
        ref = np.argmin((centers ** 2).sum(1) - 2.0 * sub @ centers.T, axis=1)
        got = codec._nearest_labels(sub, centers)
        self.assertTrue(bool((got == ref).all()))

    def test_train_encode_dim2_deterministic(self):
        w = codec.generate_matrix(64, 128, seed=3)
        a = codec.train_codebook(w, k=64, dim=2, sample_size=2048, iterations=5)
        b = codec.train_codebook(w, k=64, dim=2, sample_size=2048, iterations=5)
        self.assertTrue(bool((a == b).all()))
        rep = codec.encode_codebook(w, a, dim=2)
        self.assertEqual(rep.codes.shape, (64, 64))


class InvariantHoistTest(unittest.TestCase):
    """Feature 047: hoisted invariants, identical deterministic output."""

    def test_empty_cluster_reseed_deterministic(self):
        rng = np.random.default_rng(0)
        w = rng.standard_normal((512, 64)).astype(np.float32)
        w[:400] = w[0]  # duplicates force empty clusters at k=256
        a = codec.train_codebook(w, k=256, dim=2, iterations=10)
        b = codec.train_codebook(w, k=256, dim=2, iterations=10)
        self.assertTrue(bool((a == b).all()))
        self.assertTrue(bool(np.isfinite(a).all()))
        moments = np.ones(64)
        c = codec.train_codebook_weighted(w, moments, k=256, dim=2, iterations=10)
        d = codec.train_codebook_weighted(w, moments, k=256, dim=2, iterations=10)
        self.assertTrue(bool((c == d).all()))
        self.assertTrue(bool(np.isfinite(c).all()))


class MomentsInplaceTest(unittest.TestCase):
    """Feature 049: in-place square, bit-identical moments, input intact."""

    def test_bit_identical_and_input_untouched(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((3000, 32)).astype(np.float32)  # >1 chunk
        before = x.copy()
        got = codec.diagonal_moments(x)
        total = np.zeros(32, dtype=np.float64)
        for s in range(0, x.shape[0], 1024):
            total += (x[s:s + 1024].astype(np.float64) ** 2).sum(axis=0)
        moments = total / x.shape[0]
        expected = moments / moments.mean()
        self.assertTrue(bool((got == expected).all()))
        self.assertTrue(bool((x == before).all()))


class MomentsNormalizeInplaceTest(unittest.TestCase):
    """Feature 050: reused sum buffer + in-place normalise, bit-identical."""

    def test_bit_identical_multi_chunk(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((5000, 48)).astype(np.float32)
        got = codec.diagonal_moments(x)
        total = np.zeros(48, dtype=np.float64)
        for s in range(0, x.shape[0], 1024):
            total += (x[s:s + 1024].astype(np.float64) ** 2).sum(axis=0)
        moments = total / x.shape[0]
        expected = moments / moments.mean()
        self.assertTrue(bool((got == expected).all()))
        self.assertAlmostEqual(float(got.mean()), 1.0, places=12)


class CodebookDimZeroTest(unittest.TestCase):
    """Feature 057: dim=0 fails closed with ValueError, not a crash."""

    def test_dim_zero_rejected(self):
        w = np.zeros((2, 4), dtype=np.float32)
        cb = np.zeros((3, 0), dtype=np.float16)
        with self.assertRaises(ValueError):
            codec.encode_codebook(w, cb, dim=0)


class ErrorMetricsOverflowTest(unittest.TestCase):
    """Feature 058: huge finite vectors must not report cosine 1.0."""

    def test_orthogonal_huge_vectors(self):
        y = np.array([1e308, 0.0])
        ref = np.array([0.0, 1e308])
        got = codec.error_metrics(y, ref)
        self.assertAlmostEqual(got["cosine"], 0.0)
        self.assertAlmostEqual(got["relative_l2"], 2 ** 0.5)
        self.assertEqual(got["max_abs"], 1e308)
        same = codec.error_metrics(y, y)
        self.assertEqual(same, {"relative_l2": 0.0, "cosine": 1.0,
                                "max_abs": 0.0})


class ErrorMetricsTinyReferenceTest(unittest.TestCase):
    """Feature 059: tiny nonzero reference next to huge y is defined."""

    def test_tiny_reference_not_zero(self):
        y = np.array([1e308, 0.0])
        ref = np.array([1e-320, 0.0])
        got = codec.error_metrics(y, ref)
        self.assertAlmostEqual(got["cosine"], 1.0)
        self.assertEqual(got["relative_l2"], float("inf"))
        self.assertEqual(got["max_abs"], 1e308)
        orth = codec.error_metrics(np.array([0.0, 1e308]), ref)
        self.assertAlmostEqual(orth["cosine"], 0.0)


class ErrorMetricsRelativeNormTest(unittest.TestCase):
    """Feature 060: representable relative_l2 must not report inf."""

    def test_huge_y_unit_reference(self):
        got = codec.error_metrics(
            np.array([1e308, 1e308]), np.array([1.0, 0.0]))
        self.assertAlmostEqual(
            got["relative_l2"] / 1e308, 2 ** 0.5, places=12)
        # Truly unrepresentable magnitude still reports inf.
        got = codec.error_metrics(
            np.array([1e308, 0.0]), np.array([1e-320, 0.0]))
        self.assertEqual(got["relative_l2"], float("inf"))


class ErrorMetricsMaxAbsOverflowTest(unittest.TestCase):
    """Feature 061: unrepresentable max_abs is inf, without warning."""

    def test_opposite_sign_huge(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = codec.error_metrics(
                np.array([1e308, -1e308]), np.array([1e308, 1e308]))
        self.assertEqual(got["max_abs"], float("inf"))
        self.assertAlmostEqual(got["cosine"], 0.0)
        # Representable near-max difference stays exact-ish.
        got = codec.error_metrics(np.array([8e307]), np.array([-8e307]))
        self.assertAlmostEqual(got["max_abs"] / 1e308, 1.6, places=12)
