"""Feature 030: whole-model inference through the compressed
kernel. Synthetic only; no real fixture."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

try:
    import numpy as np
    import feature030 as F30
    from hpsi import codec
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Feature030Tests(unittest.TestCase):
    def test_smoke_kernel_forward_and_kv_cache(self):
        result = F30.smoke()
        self.assertTrue(result["smoke"])
        self.assertLess(
            result["checks"]["dim2_kernel_vs_decode_maxdiff"], 1e-4)
        self.assertTrue(result["checks"]["dim2_kv_greedy_match"])
        self.assertTrue(result["checks"]["int4_kv_greedy_match"])

    def test_artifact_roundtrip_outside_git(self):
        rng = np.random.default_rng(30)
        w = (rng.standard_normal((128, 256)) * 0.02).astype(np.float32)
        name = "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
        dim2 = codec.train_scaled_additive(
            w, 1, dim=2, group=128, sample_size=4096, iterations=3,
            init="kmeans++")
        int4 = codec.quantize_int(w, 4)
        manifest = dict(linears=[dict(name=name, shape=[128, 256])])
        with tempfile.TemporaryDirectory() as tmp:
            F30.save_artifact(tmp, {"dim2": [(name, dim2)],
                                    "int4": [(name, int4)]}, manifest)
            reps, _ = F30.load_artifact(tmp, "dim2")
            self.assertTrue(np.array_equal(reps[name].codes, dim2.codes))
            self.assertTrue(np.array_equal(reps[name].scales, dim2.scales))
            x = rng.standard_normal((1, 256)).astype(np.float32)
            np.testing.assert_allclose(
                codec.scaled_additive_kernel(x, reps[name]),
                codec.scaled_additive_kernel(x, dim2), rtol=1e-6, atol=1e-7)
            reps, _ = F30.load_artifact(tmp, "int4")
            self.assertTrue(np.array_equal(reps[name].packed, int4.packed))

    def test_lookup_paths_bound_and_equivalence(self):
        rng = np.random.default_rng(31)
        for shape in ((512, 1024), (1024, 4096), (2048, 1024), (128, 512)):
            w = (rng.standard_normal(shape) * 0.02).astype(np.float32)
            rep = codec.train_scaled_additive(
                w, 1, dim=2, group=128, sample_size=4096, iterations=3,
                init="kmeans++")
            ref_w = codec.decode_scaled_additive_reference(rep)
            for batch in (1, 128):
                x = rng.standard_normal((batch, shape[1])).astype(np.float32)
                stats = codec.KernelStats()
                y = codec.scaled_additive_lookup_kernel(x, rep, stats)
                np.testing.assert_allclose(y, x @ ref_w.T,
                                           rtol=1e-4, atol=1e-5)
                self.assertEqual(stats.dense_weight_bytes_materialized, 0)
                self.assertEqual(stats.groups_processed, shape[1] // 2)
                # Batch-1 take path (m <= 1024): groups x K table;
                # loop path: K x batch table. Both recorded.
                bound = max((shape[1] // 2) * 256, 64 * shape[0],
                            256 * batch) * 4
                self.assertLessEqual(stats.max_lookup_table_bytes, bound)

    def test_benchmark_smoke_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks" / "feature030.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue((Path(tmp) / "feature030.json").exists())


if __name__ == "__main__":
    unittest.main()
