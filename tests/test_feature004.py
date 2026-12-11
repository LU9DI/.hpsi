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
class Feature004Tests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def test_lookup_matches_slab_and_reference_dim4(self):
        cb = codec.train_codebook(self.w, dim=4, sample_size=4096,
                                  iterations=5)
        rep = codec.encode_codebook(self.w, cb, dim=4)
        y = codec.codebook_lookup_kernel(self.x, rep)
        np.testing.assert_allclose(
            y, codec.codebook_kernel(self.x, rep), rtol=1e-5, atol=1e-6)
        y_ref = self.x @ codec.decode_codebook_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_lookup_matches_slab_dim8_batch1(self):
        cb = codec.train_codebook(self.w, dim=8, sample_size=4096,
                                  iterations=5)
        rep = codec.encode_codebook(self.w, cb, dim=8)
        x1 = codec.generate_inputs(1, 256, seed=10)
        y = codec.codebook_lookup_kernel(x1, rep)
        self.assertEqual(y.shape, (1, 128))
        np.testing.assert_allclose(
            y, codec.codebook_kernel(x1, rep), rtol=1e-5, atol=1e-6)

    def test_lookup_allocation_ceiling_and_stats(self):
        w = codec.generate_matrix(1024, 1024, seed=11)
        x = codec.generate_inputs(16, 1024, seed=12)
        cb = codec.train_codebook(w, dim=4, sample_size=16384, iterations=3)
        rep = codec.encode_codebook(w, cb, dim=4)
        del w
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.codebook_lookup_kernel(x, rep, stats)
        tracemalloc.stop()
        dense_fp16 = 1024 * 1024 * 2
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertEqual(stats.max_decoded_slab_bytes, 0)
        self.assertEqual(stats.max_lookup_table_bytes, 256 * 16 * 4)
        self.assertEqual(stats.groups_processed, 1024 // 4)
        self.assertLess(stats.peak_incremental_bytes, dense_fp16 // 4)

    def test_benchmark_smoke(self):
        # Smoke output goes to a temp dir outside the repo: recorded
        # artifacts under benchmarks/results/ are evidence and must
        # never be rewritten by running the test suite (audit M-03).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "feature004.py"),
             "--size", "256", "--batch", "8", "--trials", "2",
             "--out-dir", str(out / "smoke004")],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "smoke004" / "feature004.json").read_text())
        self.assertEqual(set(report["results"]), {"slab", "lookup"})
        for name in ("slab", "lookup"):
            entry = report["results"][name]
            self.assertEqual(entry["dense_weight_bytes_materialized"], 0)
            self.assertGreater(entry["latency"]["median_ms"], 0)
        self.assertLess(report["lookup_vs_slab"]["max_abs_diff"], 1e-4)
        self.assertIn("batch_sensitivity", report)


if __name__ == "__main__":
    unittest.main()
