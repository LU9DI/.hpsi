import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from test_experimental_pipeline import synthetic_weights
from head_moments_sqrt import verdict
from hpsi.experimental_pipeline import (
    EMBED_NAMES, HEAD_MOMENTS_POWER, encode_model, load_encoded,
    quantize_model_embeddings, write_encoded)


class TestHeadMomentsSqrt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        weights = synthetic_weights()
        v1 = encode_model(weights, np.arange(32) % 64, stages=2,
                          group=128, sample_size=4096, iterations=3)
        cls.tmp = tempfile.TemporaryDirectory()
        p1 = Path(cls.tmp.name) / "v1.hpsi"
        write_encoded(p1, v1)
        cls.m1 = load_encoded(p1)
        # Skewed CAL moments: smoothing must change the trained head.
        moments = np.logspace(-3, 3, 512).astype(np.float32)
        cls.sqrt = quantize_model_embeddings(cls.m1, moments, bits=4)
        cls.raw = quantize_model_embeddings(
            cls.m1, moments, bits=4, head_moments_power=1.0)

    def test_power_is_smoothed_default(self):
        self.assertEqual(HEAD_MOMENTS_POWER, 0.5)
        head_s = self.sqrt.embed_reps[EMBED_NAMES[1]]
        head_r = self.raw.embed_reps[EMBED_NAMES[1]]
        self.assertEqual(head_s.stages, head_r.stages)
        self.assertEqual(head_s.artifact_bytes, head_r.artifact_bytes)
        self.assertFalse(np.array_equal(head_s.codebooks, head_r.codebooks))

    def test_roundtrip_no_dense(self):
        path = Path(self.tmp.name) / "v2.hpsi"
        write_encoded(path, self.sqrt)
        model = load_encoded(path)
        self.assertEqual(set(model.embed_reps), set(EMBED_NAMES))
        ppl, _ = model.perplexity(np.arange(16) % 64)
        self.assertTrue(np.isfinite(ppl) and ppl > 1)
        self.assertEqual(
            int(model.stats.dense_weight_bytes_materialized), 0)
        self.assertEqual(model.linears_payload_bytes,
                         self.m1.linears_payload_bytes)

    def test_verdict_thresholds_unchanged_from_pr101(self):
        _, checks, passed = verdict(5.0, 5.24, 3.0, 0.30, 0)
        self.assertTrue(passed and all(checks.values()))
        _, checks, passed = verdict(5.0, 5.26, 3.4, 0.29, 0)
        self.assertFalse(passed)
        self.assertFalse(checks["ppl_ok"])


if __name__ == "__main__":
    unittest.main()
