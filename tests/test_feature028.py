"""Feature 028: dim-2 scaled additive, moments^0.5, fast encode,
hybrid slab/lookup kernel. Synthetic only; no real fixture."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    import numpy as np
    from hpsi import codec
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Feature028Tests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(28)
        row_scale = np.linspace(0.01, 1.0, 128, dtype=np.float32)[:, None]
        self.w = (rng.standard_normal((128, 512)).astype(np.float32)
                  * row_scale)
        self.x = rng.standard_normal((8, 512)).astype(np.float32)
        # Heavy-tailed moments like real calibration (max/mean >> 1).
        self.moments = np.exp(rng.standard_normal(512) * 2.0)
        self.moments = self.moments / self.moments.mean()

    def _rep(self, w=None, **kw):
        return codec.train_scaled_additive(
            self.w if w is None else w, 1, dim=2,
            sample_size=8192, iterations=5, init="kmeans++", **kw)

    def test_moments_power_validation(self):
        for bad in (0.0, -0.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self._rep(moments=self.moments, moments_power=bad)
        with self.assertRaises(TypeError):
            self._rep(moments=self.moments, moments_power="0.5")
        with self.assertRaises(ValueError):
            self._rep(moments_power=0.5)  # power without moments

    def test_moments_power_one_is_027_path_and_sqrt_differs(self):
        a = self._rep(moments=self.moments)
        b = self._rep(moments=self.moments, moments_power=1.0)
        c = self._rep(moments=self.moments, moments_power=0.5)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))
        self.assertFalse(np.array_equal(a.codes, c.codes))
        self.assertEqual(a.artifact_bytes, c.artifact_bytes)

    def test_dim2_rate_beats_dim8_overhead(self):
        dim2 = self._rep(moments=self.moments, moments_power=0.5)
        dim8 = codec.train_scaled_additive(
            self.w, 4, dim=8, moments=self.moments,
            sample_size=8192, iterations=5, init="kmeans++")
        self.assertLess(dim2.artifact_bytes, dim8.artifact_bytes)
        self.assertEqual(dim2.codes.nbytes, dim8.codes.nbytes)

    def test_single_stage_refinement_skip_is_identity(self):
        wn = codec.normalize_groups(self.w, group=128)
        cb = codec.train_additive_codebooks(
            wn, stages=1, dim=2, sample_size=8192, iterations=5,
            init="kmeans++")
        r0 = codec.encode_additive(wn, cb, dim=2, refinement_passes=0)
        r2 = codec.encode_additive(wn, cb, dim=2, refinement_passes=2)
        self.assertTrue(np.array_equal(r0.codes, r2.codes))

    def test_kernels_match_reference_all_shapes(self):
        rng = np.random.default_rng(1)
        for shape in ((64, 512), (512, 512), (512, 128)):
            w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
            rep = codec.train_scaled_additive(
                w, 1, dim=2, sample_size=4096, iterations=3,
                init="kmeans++")
            ref_w = codec.decode_scaled_additive_reference(rep)
            for batch in (1, 8):
                x = rng.standard_normal((batch, shape[1])).astype(np.float32)
                for fn in (codec.scaled_additive_slab_kernel,
                           codec.scaled_additive_kernel,
                           codec.scaled_additive_lookup_kernel):
                    y = fn(x, rep)
                    np.testing.assert_allclose(
                        y, x @ ref_w.T, rtol=1e-4, atol=1e-5)

    def test_slab_stats_bounded_no_dense(self):
        rep = self._rep()
        stats = codec.KernelStats()
        codec.scaled_additive_slab_kernel(self.x, rep, stats)
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertLessEqual(stats.max_decoded_slab_bytes,
                             codec.SLAB_MAX_WEIGHTS * 4)
        self.assertEqual(stats.groups_processed, 512 // 2)

    def test_fast_kmeanspp_deterministic(self):
        a = self._rep(moments=self.moments, moments_power=0.5)
        b = self._rep(moments=self.moments, moments_power=0.5)
        self.assertTrue(np.array_equal(a.codes, b.codes))
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_benchmark_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks" / "feature028.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue((Path(tmp) / "feature028.json").exists())


if __name__ == "__main__":
    unittest.main()
