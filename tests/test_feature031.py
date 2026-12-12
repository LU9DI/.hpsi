"""Feature 031: >=1B streaming evidence. Synthetic only."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

try:
    import numpy as np
    import feature031 as F31
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Feature031Tests(unittest.TestCase):
    def test_smoke_shard_store_kernel_and_kv_cache(self):
        result = F31.smoke()
        self.assertTrue(result["smoke"])
        self.assertTrue(result["checks"]["shard_store_roundtrip"])
        self.assertLess(
            result["checks"]["dim2_kernel_vs_decode_maxdiff"], 1e-4)
        self.assertLess(
            result["checks"]["int4_kernel_vs_decode_maxdiff"], 1e-4)
        self.assertTrue(result["checks"]["dim2_kv_greedy_match"])
        self.assertTrue(result["checks"]["int4_kv_greedy_match"])

    def test_ppl_of_chunked_matches_naive(self):
        rng = np.random.default_rng(32)
        for n in (2, 63, 64, 65, 128, 512):
            logits = rng.standard_normal((n, 50)).astype(np.float32)
            ids = rng.integers(0, 50, n)
            p, nll = F31.ppl_of(logits, ids)
            lp = logits[:-1] - logits[:-1].max(-1, keepdims=True)
            lp = lp - np.log(np.exp(lp).sum(-1, keepdims=True))
            ref = float(-lp[np.arange(n - 1), ids[1:]].mean())
            self.assertAlmostEqual(nll, ref, delta=1e-5)
            self.assertAlmostEqual(p, float(np.exp(ref)), delta=1e-3)

    def test_benchmark_smoke_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable, str(ROOT / "benchmarks" / "feature031.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue((Path(tmp) / "feature031.json").exists())


if __name__ == "__main__":
    unittest.main()
