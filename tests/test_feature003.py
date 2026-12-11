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
class Feature003Tests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def test_vq_dim4_shape_and_kernel(self):
        cb = codec.train_codebook(self.w, dim=4, sample_size=4096, iterations=5)
        rep = codec.encode_codebook(self.w, cb, dim=4)
        self.assertEqual(rep.codes.shape, (128, 64))
        self.assertEqual(rep.codes.nbytes, 128 * 256 // 4)  # 2 bits/weight
        y = codec.codebook_kernel(self.x, rep)
        y_ref = self.x @ codec.decode_codebook_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_additive_determinism(self):
        cb1 = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=4096, iterations=5)
        cb2 = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=4096, iterations=5)
        self.assertTrue(np.array_equal(cb1, cb2))
        r1 = codec.encode_additive(self.w, cb1)
        r2 = codec.encode_additive(self.w, cb2)
        self.assertTrue(np.array_equal(r1.codes, r2.codes))

    def test_additive_kernel_matches_decoded_reference(self):
        for stages in (2, 4):
            cb = codec.train_additive_codebooks(
                self.w, stages=stages, sample_size=4096, iterations=5)
            rep = codec.encode_additive(self.w, cb)
            y = codec.additive_kernel(self.x, rep)
            y_ref = self.x @ codec.decode_additive_reference(rep).T
            np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_additive_byte_counts(self):
        m, n = self.w.shape
        for stages, nominal_bits in ((2, 2.0), (4, 4.0)):
            cb = codec.train_additive_codebooks(
                self.w, stages=stages, sample_size=4096, iterations=3)
            rep = codec.encode_additive(self.w, cb)
            self.assertEqual(rep.codes.shape, (stages, m, n // 8))
            self.assertEqual(rep.codes.nbytes, stages * m * n // 8)
            self.assertEqual(rep.codebooks.shape, (stages, 256, 8))
            self.assertEqual(rep.codebooks.nbytes, stages * 256 * 8 * 2)
            self.assertEqual(rep.codes.nbytes * 8 / (m * n), nominal_bits)

    def test_refinement_never_increases_weight_mse(self):
        cb = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=4096, iterations=5)
        greedy = codec.encode_additive(self.w, cb, refinement_passes=0)
        refined = codec.encode_additive(self.w, cb, refinement_passes=2)
        mse = lambda rep: float(
            ((codec.decode_additive_reference(rep) - self.w) ** 2).mean())
        self.assertLessEqual(mse(refined), mse(greedy) + 1e-12)

    def test_additive_kernel_allocation_ceiling(self):
        w = codec.generate_matrix(1024, 1024, seed=11)
        x = codec.generate_inputs(16, 1024, seed=12)
        cb = codec.train_additive_codebooks(
            w, stages=2, sample_size=16384, iterations=3)
        rep = codec.encode_additive(w, cb)
        del w
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.additive_kernel(x, rep, stats)
        tracemalloc.stop()
        dense_fp16 = 1024 * 1024 * 2
        self.assertEqual(stats.dense_weight_bytes_materialized, 0)
        self.assertEqual(stats.max_decoded_slab_bytes, 1024 * 8 * 4)
        self.assertLess(stats.peak_incremental_bytes, dense_fp16 // 4)

    def test_benchmark_smoke(self):
        # Smoke output goes to a temp dir outside the repo: recorded
        # artifacts under benchmarks/results/ are evidence and must
        # never be rewritten by running the test suite (audit M-03).
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "feature003.py"),
             "--size", "256", "--batch", "8", "--trials", "2",
             "--out-dir", str(out / "smoke003")],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "smoke003" / "feature003.json").read_text())
        self.assertEqual(set(report["results"]),
                         {"fp16", "int4", "int2", "vq_dim4",
                          "additive2", "additive4"})
        for name in ("vq_dim4", "additive2", "additive4"):
            entry = report["results"][name]
            self.assertLess(entry["artifact_bytes"],
                            report["results"]["fp16"]["artifact_bytes"])
            self.assertEqual(entry["dense_weight_bytes_materialized"], 0)
        self.assertIn("acceptance", report)


if __name__ == "__main__":
    unittest.main()
