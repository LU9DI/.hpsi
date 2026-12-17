import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
from test_experimental_pipeline import synthetic_weights
from alloc87 import verdict
from hpsi import codec
from hpsi.experimental_pipeline import (
    EMBED_NAMES, MANIFEST_KIND_V5, encode_model,
    head_lowrank_correction, load_encoded, quantize_model_embeddings,
    write_encoded)


class TestHeadLowrank(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = synthetic_weights()
        v1 = encode_model(cls.weights, np.arange(32) % 64, stages=2,
                          group=128, sample_size=4096, iterations=3)
        cls.tmp = tempfile.TemporaryDirectory()
        p1 = Path(cls.tmp.name) / "v1.hpsi"
        write_encoded(p1, v1)
        cls.m1 = load_encoded(p1)
        cls.moments = np.logspace(-2, 2, 512).astype(np.float32)
        cls.encoded = quantize_model_embeddings(
            cls.m1, cls.moments, bits=4)

    def test_correction_reduces_weighted_residual(self):
        head = self.encoded.embed_reps[EMBED_NAMES[1]]
        W = np.asarray(self.weights[EMBED_NAMES[1]], np.float32)
        A, B = head_lowrank_correction(W, head, self.moments, 4)
        self.assertEqual(A.shape, (W.shape[0], 4))
        self.assertEqual(B.shape, (4, W.shape[1]))
        w = np.sqrt(self.moments / self.moments.mean())
        residual = W - codec.decode_scaled_additive_reference(head)
        before = np.linalg.norm(residual * w[None, :])
        after = np.linalg.norm(
            (residual - A.astype(np.float32) @ B.astype(np.float32))
            * w[None, :])
        self.assertLess(after, before)

    def test_correction_rejects_bad_inputs(self):
        head = self.encoded.embed_reps[EMBED_NAMES[1]]
        W = np.asarray(self.weights[EMBED_NAMES[1]], np.float32)
        for rank, moments in ((0, self.moments), (9999, self.moments),
                              (4, -self.moments), (4, self.moments[:8])):
            with self.assertRaises(ValueError):
                head_lowrank_correction(W, head, moments, rank)

    def test_v5_roundtrip_no_dense_payload_counts_correction(self):
        encoded = quantize_model_embeddings(self.m1, self.moments, bits=4)
        head = encoded.embed_reps[EMBED_NAMES[1]]
        encoded.head_correction = head_lowrank_correction(
            np.asarray(self.weights[EMBED_NAMES[1]], np.float32),
            head, self.moments, 4)
        path = Path(self.tmp.name) / "v5.hpsi"
        write_encoded(path, encoded)
        model = load_encoded(path)
        self.assertEqual(model.manifest["kind"], MANIFEST_KIND_V5)
        self.assertEqual(model.embeddings_payload_bytes,
                         encoded.embeddings_payload_bytes)
        for i in range(2):
            self.assertTrue(np.array_equal(
                model.head_correction[i],
                encoded.head_correction[i].astype(np.float32)))
        ppl, _ = model.perplexity(np.arange(16) % 64)
        self.assertTrue(np.isfinite(ppl) and ppl > 1)
        self.assertEqual(
            int(model.stats.dense_weight_bytes_materialized), 0)

    def test_bad_correction_shape_refused_on_write(self):
        encoded = quantize_model_embeddings(self.m1, self.moments, bits=4)
        encoded.head_correction = (
            np.zeros((3, 2), np.float16), np.zeros((2, 512), np.float16))
        with self.assertRaises(ValueError):
            write_encoded(Path(self.tmp.name) / "bad.hpsi", encoded)

    def test_alloc87_verdict_thresholds(self):
        _, passed = verdict(4.0, [0.049, 0.02], 0.035, 0, True)
        self.assertTrue(passed)
        checks, passed = verdict(3.99, [0.01, 0.01], 0.01, 0, True)
        self.assertFalse(passed)
        self.assertFalse(checks["whole_compression_ok"])


if __name__ == "__main__":
    unittest.main()
