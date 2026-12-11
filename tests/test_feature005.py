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
class Feature005Tests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def _rep(self, stages):
        codebooks = codec.train_additive_codebooks(
            self.w, stages=stages, sample_size=4096, iterations=5)
        return codec.encode_additive(self.w, codebooks)

    def test_lookup_matches_slab_and_reference_2_stages(self):
        rep = self._rep(2)
        y = codec.additive_lookup_kernel(self.x, rep)
        np.testing.assert_allclose(
            y, codec.additive_kernel(self.x, rep), rtol=1e-5, atol=1e-6)
        y_ref = self.x @ codec.decode_additive_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_lookup_matches_slab_4_stages_batch1(self):
        rep = self._rep(4)
        x1 = codec.generate_inputs(1, 256, seed=10)
        y = codec.additive_lookup_kernel(x1, rep)
        self.assertEqual(y.shape, (1, 128))
        np.testing.assert_allclose(
            y, codec.additive_kernel(x1, rep), rtol=1e-5, atol=1e-6)
        y_ref = x1 @ codec.decode_additive_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_lookup_allocation_ceiling_and_stats(self):
        w = codec.generate_matrix(1024, 1024, seed=11)
        x = codec.generate_inputs(16, 1024, seed=12)
        codebooks = codec.train_additive_codebooks(
            w, stages=4, sample_size=16384, iterations=3)
        rep = codec.encode_additive(w, codebooks)
        del w
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.additive_lookup_kernel(x, rep, stats)
        tracemalloc.stop()
        dense_fp16 = 1024 * 1024 * 2
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertEqual(stats.max_decoded_slab_bytes, 0)
        self.assertEqual(stats.max_lookup_table_bytes, 256 * 16 * 4)
        self.assertEqual(stats.groups_processed, 1024 // 8)
        # Codes are stored transposed by the representation, so the
        # peak no longer includes a per-call codes transpose (512 KiB
        # here at 4 stages before the layout change); the ceiling is a
        # quarter of the dense FP16 size. A dense fp32 materialization
        # alone would be 2x dense_fp16.
        self.assertLess(stats.peak_incremental_bytes, dense_fp16 // 4)

    def test_benchmark_smoke(self):
        # Smoke output goes to a temp dir outside the repo: recorded
        # artifacts under benchmarks/results/ are evidence and must
        # never be rewritten by running the test suite (audit M-03).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "feature005.py"),
             "--size", "256", "--batch", "8", "--trials", "2",
             "--out-dir", str(out / "smoke005")],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "smoke005" / "feature005.json").read_text())
        self.assertEqual(set(report["variants"]), {"additive2", "additive4"})
        for variant in report["variants"].values():
            self.assertEqual(set(variant["results"]), {"slab", "lookup"})
            for entry in variant["results"].values():
                self.assertEqual(entry["dense_weight_bytes_materialized"], 0)
                self.assertGreater(entry["latency"]["median_ms"], 0)
            self.assertLess(variant["lookup_vs_slab"]["max_abs_diff"], 1e-4)
            self.assertIn("batch_sensitivity", variant)


if __name__ == "__main__":
    unittest.main()
