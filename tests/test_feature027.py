import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Feature027Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27)
        # Rows/groups with very different magnitudes: the regime where a
        # global codebook without group scales fails (Feature 027).
        row_scale = np.linspace(0.01, 1.0, 128, dtype=np.float32)[:, None]
        self.w = (rng.standard_normal((128, 512)).astype(np.float32)
                  * row_scale)
        self.x = rng.standard_normal((8, 512)).astype(np.float32)
        self.moments = codec.diagonal_moments(
            rng.standard_normal((64, 512)).astype(np.float32))

    def _rep(self, **kw):
        return codec.train_scaled_additive(
            self.w, 2, sample_size=8192, iterations=5,
            init="kmeans++", **kw)

    def test_kernel_matches_decoded_reference(self):
        for kw in ({}, {"moments": self.moments}, {"clip": 3.0},
                   {"group": 64}):
            rep = self._rep(**kw)
            y = codec.scaled_additive_lookup_kernel(self.x, rep)
            y_ref = self.x @ codec.decode_scaled_additive_reference(rep).T
            np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)
            self.assertEqual(rep.scales.dtype, np.float16)
            self.assertEqual(rep.scales.shape,
                             (128, 512 // rep.group))

    def test_kernel_batch1_and_stats(self):
        rep = self._rep()
        stats = codec.KernelStats()
        y = codec.scaled_additive_lookup_kernel(self.x[:1], rep, stats)
        y_ref = self.x[:1] @ codec.decode_scaled_additive_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertEqual(stats.groups_processed, 512 // rep.dim)

    def test_fitted_scales_never_increase_mse(self):
        w_norm = codec.normalize_groups(self.w, group=128)
        codebooks = codec.train_additive_codebooks(
            w_norm, stages=2, sample_size=8192, iterations=5,
            init="kmeans++")
        plain = codec.encode_additive(w_norm, codebooks)
        unscaled_mse = float(((codec.decode_additive_reference(plain)
                               - w_norm) ** 2).mean())
        scaled = codec.fit_additive_group_scales(self.w, plain, group=128)
        # Compare on the original matrix against the RMS scales that
        # normalize_groups divided by (a feasible scale choice).
        rms = np.sqrt((self.w.reshape(128, 4, 128) ** 2).mean(axis=2))
        dec = codec.decode_additive_reference(plain).reshape(128, 4, 128)
        feasible = (dec * rms[:, :, None]).reshape(128, 512)
        fitted = codec.decode_scaled_additive_reference(scaled)
        self.assertLessEqual(float(((fitted - self.w) ** 2).mean()),
                             float(((feasible - self.w) ** 2).mean())
                             * 1.001)  # fp16 scale rounding slack
        self.assertGreater(unscaled_mse, 0.0)

    def test_scaled_beats_unscaled_on_heterogeneous_rows(self):
        rep = self._rep()
        scaled_mse = float(((codec.decode_scaled_additive_reference(rep)
                             - self.w) ** 2).mean())
        codebooks = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=8192, iterations=5,
            init="kmeans++")
        plain = codec.encode_additive(self.w, codebooks)
        plain_mse = float(((codec.decode_additive_reference(plain)
                            - self.w) ** 2).mean())
        self.assertLess(scaled_mse, plain_mse)

    def test_artifact_bytes_counts_scales_and_codebooks(self):
        rep = self._rep()
        self.assertEqual(
            rep.artifact_bytes,
            rep.codes.nbytes + rep.codebooks.nbytes + rep.scales.nbytes)
        self.assertEqual(rep.stages, 2)

    def test_validation(self):
        rep = self._rep()
        with self.assertRaises(ValueError):
            codec.ScaledAdditiveRepresentation(
                rep.codes, rep.codebooks, rep.scales[:, :2], rep.shape)
        with self.assertRaises(ValueError):
            codec.train_scaled_additive(self.w, 2, group=100)
        with self.assertRaises(ValueError):
            codec.train_scaled_additive(self.w, 0)
        with self.assertRaises(ValueError):
            codec.train_scaled_additive(self.w, 2, clip=0.0)
        with self.assertRaises(TypeError):
            codec.train_scaled_additive(self.w, 2, clip="3")
        with self.assertRaises(ValueError):
            codec.train_scaled_additive(
                self.w, 2, moments=np.zeros(512, dtype=np.float32))
        with self.assertRaises(ValueError):
            codec.fit_additive_group_scales(
                self.w[:64], codec.encode_additive(
                    codec.normalize_groups(self.w, group=128),
                    codec.train_additive_codebooks(
                        codec.normalize_groups(self.w, group=128),
                        stages=1, sample_size=4096, iterations=3)))

    def test_benchmark_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks" / "feature027.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            self.assertTrue((Path(tmp) / "feature027.json").exists())
            self.assertTrue((Path(tmp) / "feature027.md").exists())

    def test_zero_matrix(self):
        rep = codec.train_scaled_additive(
            np.zeros((16, 256), dtype=np.float32), 2,
            sample_size=1024, iterations=3)
        y = codec.scaled_additive_lookup_kernel(
            np.ones((2, 256), dtype=np.float32), rep)
        np.testing.assert_allclose(y, 0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
