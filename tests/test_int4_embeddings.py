import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_experimental_pipeline import synthetic_weights
from hpsi import codec
from hpsi.experimental_pipeline import (
    EMBED_NAMES, encode_model, load_encoded, quantize_model_embeddings,
    write_encoded)


class TestInt4Embeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = synthetic_weights()
        cls.encoded = encode_model(
            cls.weights, np.arange(32) % 64, stages=2, group=128,
            sample_size=4096, iterations=3, embedding_bits=4)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "v2.hpsi"
        write_encoded(cls.path, cls.encoded)
        cls.model = load_encoded(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_embeddings_coded_not_raw(self):
        self.assertEqual(set(self.model.embed_reps), set(EMBED_NAMES))
        for name in EMBED_NAMES:
            self.assertNotIn(name, self.model.raw)
            rep = self.model.embed_reps[name]
            self.assertEqual(rep.group, 128)
            np.testing.assert_array_equal(
                rep.scales, self.encoded.embed_reps[name].scales)
        self.assertEqual(self.model.embed_reps[EMBED_NAMES[0]].bits, 4)
        self.assertEqual(self.model.embed_reps[EMBED_NAMES[1]].stages, 5)
        fp16 = sum(self.weights[n].size for n in EMBED_NAMES) * 2
        # Tiny synthetic vocab: codebook overhead dominates; the 30%
        # threshold is measured at real vocab in the benchmark.
        self.assertLess(self.model.embeddings_payload_bytes, fp16)

    def test_lookup_and_head_match_dense_decode(self):
        ids = np.arange(16) % 64
        logits = self.model.forward(ids)
        self.assertEqual(logits.shape, (16, 64))
        self.assertTrue(np.isfinite(logits).all())
        ppl, _ = self.model.perplexity(ids)
        self.assertTrue(np.isfinite(ppl) and ppl > 1)
        # Head kernel equals dense decode of the coded rep (reference only).
        rng = np.random.default_rng(2)
        h = rng.standard_normal((3, 512)).astype(np.float32)
        head = self.model.embed_reps[EMBED_NAMES[1]]
        ref = h @ codec.decode_scaled_additive_reference(head).T
        np.testing.assert_allclose(
            codec.scaled_additive_kernel(h, head), ref, rtol=1e-4, atol=1e-4)
        self.assertEqual(
            int(self.model.stats.dense_weight_bytes_materialized), 0)

    def test_v1_upgrade_path(self):
        v1 = encode_model(self.weights, np.arange(32) % 64, stages=2,
                          group=128, sample_size=4096, iterations=3)
        p1 = Path(self.tmp.name) / "v1.hpsi"
        write_encoded(p1, v1)
        m1 = load_encoded(p1)
        self.assertEqual(m1.embed_reps, {})
        moments = np.ones(512, np.float32)
        v2 = quantize_model_embeddings(m1, moments, bits=4)
        p2 = Path(self.tmp.name) / "v2b.hpsi"
        write_encoded(p2, v2)
        m2 = load_encoded(p2)
        self.assertEqual(set(m2.embed_reps), set(EMBED_NAMES))
        self.assertEqual(m2.linears_payload_bytes, m1.linears_payload_bytes)
        self.assertLess(m2.container_bytes, m1.container_bytes)


if __name__ == "__main__":
    unittest.main()
