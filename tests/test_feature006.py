import json
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipIf(np is None, "numpy not installed")
class Feature006Tests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def _rep(self):
        codebook = codec.train_codebook(
            self.w, dim=4, sample_size=4096, iterations=5)
        return codec.encode_codebook(self.w, codebook, dim=4)

    def test_posthoc_kernel_matches_decoded_reference(self):
        scaled = codec.fit_group_scales(self.w, self._rep(), group=128)
        self.assertEqual(scaled.scales.shape, (128, 2))
        self.assertEqual(scaled.scales.dtype, np.float16)
        y = codec.scaled_codebook_lookup_kernel(self.x, scaled)
        y_ref = self.x @ codec.decode_scaled_reference(scaled).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_normalized_kernel_matches_reference_batch1(self):
        w_norm = codec.normalize_groups(self.w, group=128)
        codebook = codec.train_codebook(
            w_norm, dim=4, sample_size=4096, iterations=5)
        rep = codec.encode_codebook(w_norm, codebook, dim=4)
        scaled = codec.fit_group_scales(self.w, rep, group=128)
        x1 = codec.generate_inputs(1, 256, seed=10)
        y = codec.scaled_codebook_lookup_kernel(x1, scaled)
        self.assertEqual(y.shape, (1, 128))
        y_ref = x1 @ codec.decode_scaled_reference(scaled).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_fitted_scales_never_increase_weight_mse(self):
        rep = self._rep()
        scaled = codec.fit_group_scales(self.w, rep, group=64)
        mse_unscaled = float(((self.w - codec.decode_codebook_reference(rep)) ** 2).sum())
        mse_scaled = float(((self.w - codec.decode_scaled_reference(scaled)) ** 2).sum())
        # fp16 scale storage can only perturb the optimum slightly
        self.assertLessEqual(mse_scaled, mse_unscaled * 1.001)

    def test_zero_groups_and_validation(self):
        w = self.w.copy()
        w[:, :128] = 0.0
        w_norm = codec.normalize_groups(w, group=128)
        self.assertTrue(np.all(w_norm[:, :128] == 0.0))
        self.assertTrue(np.all(np.isfinite(w_norm)))
        rep = self._rep()
        with self.assertRaises(ValueError):
            codec.fit_group_scales(self.w, rep, group=96)  # does not divide n
        with self.assertRaises(ValueError):
            codec.fit_group_scales(self.w, rep, group=6)  # not multiple of dim
        scaled = codec.fit_group_scales(self.w, rep, group=128)
        # Invalid representations are now rejected at construction
        # (security audit), before any kernel sees them.
        with self.assertRaises(ValueError):
            codec.ScaledCodebookRepresentation(
                scaled.codes, scaled.codebook, scaled.scales[:, :1],
                scaled.shape, dim=4, group=128)

    def test_allocation_ceiling_and_stats(self):
        w = codec.generate_matrix(1024, 1024, seed=11)
        x = codec.generate_inputs(16, 1024, seed=12)
        codebook = codec.train_codebook(
            w, dim=4, sample_size=16384, iterations=3)
        rep = codec.encode_codebook(w, codebook, dim=4)
        scaled = codec.fit_group_scales(w, rep, group=128)
        del w
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.scaled_codebook_lookup_kernel(x, scaled, stats)
        tracemalloc.stop()
        dense_fp16 = 1024 * 1024 * 2
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertEqual(stats.max_decoded_slab_bytes, 0)
        self.assertEqual(stats.max_lookup_table_bytes, 256 * 16 * 4)
        self.assertEqual(stats.groups_processed, 1024 // 4)
        # Peak accounting: accumulator, group buffer and gather
        # temporary (64 KiB each), fp32 scales (32 KiB) and the
        # K x batch table (16 KiB). Codes are stored transposed by the
        # representation, so no per-call codes transpose (256 KiB here
        # before the layout change) is in the peak. The ceiling is
        # that sum plus slack, still well under half the dense FP16
        # size; a dense fp32 materialization alone would be
        # 2x dense_fp16.
        accounted = (3 * 1024 * 16 * 4 + 1024 * 8 * 4 + 256 * 16 * 4)
        self.assertLess(stats.peak_incremental_bytes, accounted + 65536)
        self.assertLess(stats.peak_incremental_bytes, dense_fp16 // 2)

    def test_benchmark_smoke(self):
        # Smoke output goes to a temp dir outside the repo: recorded
        # artifacts under benchmarks/results/ are evidence and must
        # never be rewritten by running the test suite (audit M-03).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "feature006.py"),
             "--size", "256", "--batch", "8", "--trials", "2",
             "--out-dir", str(out / "smoke006")],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "smoke006" / "feature006.json").read_text())
        self.assertEqual(set(report["results"]),
                         {"vq_dim4", "vq_dim4_scaled128_posthoc",
                          "vq_dim4_scaled128_normalized", "int2"})
        for name, entry in report["results"].items():
            self.assertGreater(entry["latency"]["median_ms"], 0)
            self.assertGreater(entry["artifact_bytes"], 0)
            if name != "int2":
                self.assertEqual(entry["dense_weight_bytes_materialized"], 0)
        scaled = report["results"]["vq_dim4_scaled128_posthoc"]
        self.assertGreater(scaled["artifact_bytes"],
                           report["results"]["vq_dim4"]["artifact_bytes"])
        self.assertIn("256", report["group_sensitivity_posthoc"])
        self.assertIn("ac001_pass", report["acceptance"])


if __name__ == "__main__":
    unittest.main()
