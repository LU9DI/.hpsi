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
class Feature002Tests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)

    def test_splits_disjoint_seeds_and_values(self):
        splits = codec.input_splits(4, 64)
        self.assertEqual(len({codec.SEED_CALIBRATION, codec.SEED_VALIDATION,
                              codec.SEED_HELD_OUT}), 3)
        self.assertFalse(np.array_equal(splits["calibration"], splits["held_out"]))

    def test_int_packing_bounds_and_kernel(self):
        for bits in (4, 2):
            rep = codec.quantize_int(self.w, bits)
            self.assertEqual(rep.packed.shape, (128, 256 * bits // 8))
            y = codec.int_kernel(self.x, rep)
            y_ref = codec.fp16_kernel(self.x, self.w.astype(np.float16))
            err = codec.error_metrics(y, y_ref)
            self.assertLess(err["relative_l2"], 0.6 if bits == 2 else 0.2)

    def test_codebook_determinism(self):
        cb1 = codec.train_codebook(self.w, sample_size=4096, iterations=5)
        cb2 = codec.train_codebook(self.w, sample_size=4096, iterations=5)
        self.assertTrue(np.array_equal(cb1, cb2))
        r1 = codec.encode_codebook(self.w, cb1)
        r2 = codec.encode_codebook(self.w, cb2)
        self.assertTrue(np.array_equal(r1.codes, r2.codes))

    def test_codebook_kernel_matches_decoded_reference(self):
        cb = codec.train_codebook(self.w, sample_size=4096, iterations=5)
        rep = codec.encode_codebook(self.w, cb)
        y = codec.codebook_kernel(self.x, rep)
        y_ref = self.x @ codec.decode_codebook_reference(rep).T
        np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-5)

    def test_codebook_kernel_allocation_ceiling(self):
        w = codec.generate_matrix(1024, 1024, seed=11)
        x = codec.generate_inputs(16, 1024, seed=12)
        cb = codec.train_codebook(w, sample_size=16384, iterations=3)
        rep = codec.encode_codebook(w, cb)
        del w
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.codebook_kernel(x, rep, stats)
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
            [sys.executable, str(ROOT / "benchmarks" / "feature002.py"),
             "--size", "256", "--batch", "8", "--trials", "2",
             "--out-dir", str(out / "smoke")],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((out / "smoke" / "feature002.json").read_text())
        self.assertEqual(set(report["results"]),
                         {"fp16", "int4", "int2", "codebook"})
        self.assertLess(report["results"]["codebook"]["artifact_bytes"],
                        report["results"]["fp16"]["artifact_bytes"])


if __name__ == "__main__":
    unittest.main()
