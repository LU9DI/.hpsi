import math, sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import codec
from hpsi.experimental_pipeline import (
    PROFILE_BUCKETS, STAGES, GROUP, _attention, _gelu, encode_model,
    load_encoded,
    residual_names, write_encoded)


def synthetic_weights(seed=7):
    rng = np.random.default_rng(seed)
    w = {}
    def mat(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)
    w["gpt_neox.embed_in.weight"] = mat(64, 512)
    w["embed_out.weight"] = mat(64, 512)
    p = "gpt_neox.layers.0."
    for norm in ("input_layernorm", "post_attention_layernorm"):
        w[p + norm + ".weight"] = np.ones(512, np.float32)
        w[p + norm + ".bias"] = np.zeros(512, np.float32)
    w[p + "attention.query_key_value.weight"] = mat(1536, 512)
    w[p + "attention.query_key_value.bias"] = np.zeros(1536, np.float32)
    w[p + "attention.dense.weight"] = mat(512, 512)
    w[p + "attention.dense.bias"] = np.zeros(512, np.float32)
    w[p + "mlp.dense_h_to_4h.weight"] = mat(2048, 512)
    w[p + "mlp.dense_h_to_4h.bias"] = np.zeros(2048, np.float32)
    w[p + "mlp.dense_4h_to_h.weight"] = mat(512, 2048)
    w[p + "mlp.dense_4h_to_h.bias"] = np.zeros(512, np.float32)
    w["gpt_neox.final_layer_norm.weight"] = np.ones(512, np.float32)
    w["gpt_neox.final_layer_norm.bias"] = np.zeros(512, np.float32)
    return w


class TestExperimentalPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = synthetic_weights()
        cls.encoded = encode_model(
            cls.weights, np.arange(32) % 64, stages=2, group=128,
            sample_size=4096, iterations=3)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "model.hpsi"
        write_encoded(cls.path, cls.encoded)
        cls.model = load_encoded(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_approved_defaults(self):
        self.assertEqual((STAGES, GROUP), (5, 128))
        self.assertEqual(residual_names(6), [
            f"gpt_neox.layers.{i}.attention.query_key_value.weight"
            for i in range(6)])

    def test_qkv_residual_rest_coded(self):
        qkv = "gpt_neox.layers.0.attention.query_key_value.weight"
        self.assertIn(qkv, self.model.raw)
        self.assertNotIn(qkv, self.model.reps)
        self.assertEqual(len(self.model.reps), 3)
        np.testing.assert_array_equal(
            self.model.raw[qkv],
            self.weights[qkv].astype(np.float16).astype(np.float32))

    def test_container_roundtrip_reps_exact(self):
        for name, rep in self.encoded.reps.items():
            got = self.model.reps[name]
            np.testing.assert_array_equal(got.codes, rep.codes)
            np.testing.assert_array_equal(got.codebooks, rep.codebooks)
            np.testing.assert_array_equal(got.scales, rep.scales)
        self.assertEqual(self.model.linears_payload_bytes,
                         self.encoded.linears_payload_bytes)
        self.assertGreater(self.model.container_bytes,
                           self.model.linears_payload_bytes)

    def test_kernel_linear_matches_dense_decode_no_dense_materialised(self):
        rng = np.random.default_rng(1)
        for name, rep in self.model.reps.items():
            x = rng.standard_normal((4, rep.shape[1])).astype(np.float32)
            y = self.model.linear(name, x)
            ref = x @ codec.decode_scaled_additive_reference(rep).T
            np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-4)
        self.assertEqual(
            int(self.model.stats.dense_weight_bytes_materialized), 0)

    def test_gelu_vectorized_matches_exact_erf(self):
        # Regression (2026-12-17): _gelu used np.vectorize(math.erf)
        # (Python per element, dominated whole-model other). The
        # vectorized Abramowitz-Stegun erf must stay within 1e-6
        # of exact erf GELU and preserve dtype.
        for dtype in (np.float32, np.float64):
            x = np.linspace(-12, 12, 24001).astype(dtype)
            exact = 0.5 * x.astype(np.float64) * (
                1 + np.vectorize(math.erf)(
                    x.astype(np.float64) / math.sqrt(2)))
            got = _gelu(x)
            self.assertEqual(got.dtype, dtype)
            self.assertLessEqual(
                float(np.max(np.abs(got.astype(np.float64) - exact))),
                1e-6, dtype)
        self.assertEqual(float(_gelu(np.array([0.0], np.float32))[0]), 0.0)

    def test_forward_profile_subtimers_numerics_unchanged(self):
        ids = np.arange(16) % 64
        profile = {}
        got = self.model.forward(ids, profile=profile)
        np.testing.assert_array_equal(got, self.model.forward(ids))
        # 1 layer: ln 2*1+1, rotary 2, gelu 1, embed 1, cast 2
        # (embed rows + head matrix widening), attn 1, raw_matmul 1
        # (residual QKV only; coded linears go through the kernel).
        expected = dict(gelu=1, ln=3, rotary=2, embed=1, cast=2,
                        attn=1, raw_matmul=1)
        self.assertEqual(set(PROFILE_BUCKETS), set(expected))
        for bucket, calls in expected.items():
            self.assertEqual(profile[bucket + "_calls"], calls, bucket)
            self.assertGreaterEqual(profile[bucket + "_s"], 0.0, bucket)

    def test_attention_inplace_matches_allocating_reference(self):
        # Regression: _attention scales/exps in place on the scores
        # array (fewer temporaries); must stay bit-identical to the
        # allocating reference and keep causal masking exact.
        rng = np.random.default_rng(3)
        q, k, v = (rng.standard_normal((2, 9, 64)).astype(np.float32)
                   for _ in range(3))
        mask = np.triu(np.ones((9, 9), bool), 1)
        att = q @ k.transpose(0, 2, 1) / math.sqrt(64)
        att = np.where(mask, -1e30, att)
        att -= att.max(-1, keepdims=True)
        att = np.exp(att)
        att /= att.sum(-1, keepdims=True)
        np.testing.assert_array_equal(_attention(q, k, v, mask),
                                      att @ v)
        # First position attends only to itself.
        np.testing.assert_allclose(_attention(q, k, v, mask)[:, 0],
                                   v[:, 0], rtol=1e-6, atol=1e-6)

    def test_inference_end_to_end(self):
        ids = np.arange(16) % 64
        logits = self.model.forward(ids)
        self.assertEqual(logits.shape, (16, 64))
        self.assertTrue(np.isfinite(logits).all())
        ppl, nll = self.model.perplexity(ids)
        self.assertTrue(np.isfinite(ppl) and ppl > 1)
        # Deterministic: same container, same logits.
        again = load_encoded(self.path).forward(ids)
        np.testing.assert_array_equal(logits, again)


if __name__ == "__main__":
    unittest.main()
