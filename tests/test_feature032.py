"""Feature 032: fast encode. Synthetic only, no real model."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

try:
    import numpy as np
    import feature032 as F32
    from hpsi import codec
except ImportError:
    np = None


def brute_force_labels(sub, weights, centers):
    """Float64 reference argmin, chunked."""
    labels = np.empty(len(sub), dtype=np.int32)
    c = centers.astype(np.float64)
    for s in range(0, len(sub), 4096):
        x = sub[s:s + 4096].astype(np.float64)
        a = weights[s:s + 4096].astype(np.float64)
        dist = (a[:, None, :] * (x[:, None, :] - c[None]) ** 2).sum(2)
        labels[s:s + 4096] = np.argmin(dist, axis=1)
    return labels


@unittest.skipIf(np is None, "numpy not installed")
class FastLabelsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(320)

    def _case(self, n, weight_std):
        sub = self.rng.standard_normal((n, 2)).astype(np.float32)
        weights = np.exp(self.rng.standard_normal((n, 2))
                         * weight_std).astype(np.float32)
        centers = (self.rng.standard_normal((256, 2))
                   * 0.8).astype(np.float32)
        return sub, weights, centers

    def test_exact_bcast_matches_brute_force(self):
        sub, weights, centers = self._case(20000, 0.5)
        ref = brute_force_labels(sub, weights, centers)
        got = codec._weighted_labels(sub, weights, centers)
        self.assertGreater(float((got == ref).mean()), 0.9999)

    def test_fast_shortlist_agreement_and_distortion(self):
        for weight_std in (0.35, 1.0):
            sub, weights, centers = self._case(262144, weight_std)
            exact = codec._weighted_labels(sub, weights, centers)
            fast = codec._weighted_labels_fast(sub, weights, centers)
            self.assertGreater(float((fast == exact).mean()), 0.999)
            d_exact = F32.distortion(sub, weights, centers, exact)
            d_fast = F32.distortion(sub, weights, centers, fast)
            self.assertLess((d_fast - d_exact) / d_exact, 1e-3)

    def test_fast_fallbacks_are_exact(self):
        # Small input, dim != 2 and small codebook take exact path.
        sub, weights, centers = self._case(1000, 0.5)
        np.testing.assert_array_equal(
            codec._weighted_labels_fast(sub, weights, centers),
            codec._weighted_labels(sub, weights, centers))
        sub4 = self.rng.standard_normal((200000, 4)).astype(np.float32)
        w4 = np.ones((200000, 4), np.float32)
        c4 = self.rng.standard_normal((256, 4)).astype(np.float32)
        np.testing.assert_array_equal(
            codec._weighted_labels_fast(sub4, w4, c4),
            codec._weighted_labels(sub4, w4, c4))
        sub, weights, _ = self._case(200000, 0.5)
        small = self.rng.standard_normal((16, 2)).astype(np.float32)
        np.testing.assert_array_equal(
            codec._weighted_labels_fast(sub, weights, small),
            codec._weighted_labels(sub, weights, small))

    def test_fast_zero_weights_rows_exact(self):
        sub, weights, centers = self._case(200000, 0.5)
        weights[::7, 0] = 0.0
        exact = codec._weighted_labels(sub, weights, centers)
        fast = codec._weighted_labels_fast(sub, weights, centers)
        np.testing.assert_array_equal(fast[::7], exact[::7])
        self.assertGreater(float((fast == exact).mean()), 0.999)

    def test_fast_deterministic(self):
        sub, weights, centers = self._case(262144, 0.5)
        a = codec._weighted_labels_fast(sub, weights, centers)
        b = codec._weighted_labels_fast(sub, weights, centers)
        np.testing.assert_array_equal(a, b)

    def test_train_scaled_additive_unchanged_structure(self):
        w = (self.rng.standard_normal((2048, 1024))
             * 0.02).astype(np.float32)
        moments = np.exp(self.rng.standard_normal(1024) * 0.5)
        moments /= moments.mean()
        rep = codec.train_scaled_additive(
            w, 1, dim=2, group=128, moments=moments,
            moments_power=0.5, sample_size=16384, iterations=5,
            init='kmeans++')
        self.assertEqual(rep.codes.dtype, np.uint8)
        self.assertEqual(rep.codebooks.dtype, np.float16)
        self.assertEqual(rep.scales.dtype, np.float16)
        dec = codec.decode_scaled_additive_reference(rep)
        self.assertLess(float(((dec - w) ** 2).mean()),
                        float((w ** 2).mean()) * 0.2)

    def test_moments_forward_fast_matches_reference(self):
        # Tiny synthetic GPT-NeoX: fast moments (pre-transpose,
        # skip head) vs F29.forward capture.
        import feature029 as F29
        rng = np.random.default_rng(321)
        cfg = dict(hidden_size=64, num_attention_heads=4,
                   num_hidden_layers=2, intermediate_size=128,
                   vocab_size=50, rotary_pct=0.25,
                   layer_norm_eps=1e-5)
        W = {'gpt_neox.embed_in.weight':
             rng.standard_normal((50, 64)).astype(np.float32) * 0.02,
             'embed_out.weight':
             rng.standard_normal((50, 64)).astype(np.float32) * 0.02,
             'gpt_neox.final_layer_norm.weight': np.ones(64, np.float32),
             'gpt_neox.final_layer_norm.bias': np.zeros(64, np.float32)}
        for layer in range(2):
            p = f'gpt_neox.layers.{layer}.'
            for suffix, shape in (
                    ('attention.query_key_value', (192, 64)),
                    ('attention.dense', (64, 64)),
                    ('mlp.dense_h_to_4h', (128, 64)),
                    ('mlp.dense_4h_to_h', (64, 128))):
                W[p + suffix + '.weight'] = (
                    rng.standard_normal(shape) * 0.02).astype(np.float32)
                W[p + suffix + '.bias'] = np.zeros(shape[0], np.float32)
            for suffix in ('input_layernorm',
                           'post_attention_layernorm'):
                W[p + suffix + '.weight'] = np.ones(64, np.float32)
                W[p + suffix + '.bias'] = np.zeros(64, np.float32)
        ids = rng.integers(0, 50, 16)
        ref = {}
        F29.forward(W, ids, cfg, capture_moments=ref)
        fast = F32.moments_forward_fast(W, ids, cfg)
        self.assertEqual(sorted(ref), sorted(fast))
        for name in ref:
            np.testing.assert_allclose(fast[name], ref[name],
                                       rtol=1e-4, atol=1e-6)

    def test_benchmark_smoke_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run(
                [sys.executable,
                 str(ROOT / "benchmarks" / "feature032.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue((Path(tmp) / "feature032.json").exists())


if __name__ == "__main__":
    unittest.main()
