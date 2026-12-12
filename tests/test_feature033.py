"""Feature 033: einsum moments + eval 2048. Synthetic only."""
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
    import feature027 as F
    import feature031 as F31
    import feature032 as F32
    import feature033 as F33
    from hpsi import codec
except ImportError:
    np = None


def tiny_model(rng, layers=2, hidden=64, heads=4, vocab=200):
    cfg = dict(hidden_size=hidden, num_hidden_layers=layers,
               num_attention_heads=heads, intermediate_size=4 * hidden,
               vocab_size=vocab, rotary_pct=0.25,
               layer_norm_eps=1e-5)
    W = {'gpt_neox.embed_in.weight':
         (rng.standard_normal((vocab, hidden)) * 0.1).astype(np.float32),
         'embed_out.weight':
         (rng.standard_normal((vocab, hidden)) * 0.1).astype(np.float32),
         'gpt_neox.final_layer_norm.weight':
         np.ones(hidden, np.float32),
         'gpt_neox.final_layer_norm.bias':
         np.zeros(hidden, np.float32)}
    for L in range(layers):
        p = f'gpt_neox.layers.{L}.'
        for s, shape in (('attention.query_key_value.weight',
                          (3 * hidden, hidden)),
                         ('attention.dense.weight', (hidden, hidden)),
                         ('mlp.dense_h_to_4h.weight',
                          (4 * hidden, hidden)),
                         ('mlp.dense_4h_to_h.weight',
                          (hidden, 4 * hidden))):
            W[p + s] = (rng.standard_normal(shape)
                        * 0.05).astype(np.float32)
            W[p + s[:-len('.weight')] + '.bias'] = \
                np.zeros(shape[0], np.float32)
        for s in ('input_layernorm', 'post_attention_layernorm'):
            W[p + s + '.weight'] = np.ones(hidden, np.float32)
            W[p + s + '.bias'] = np.zeros(hidden, np.float32)
    return cfg, W


class DictStore:
    """ShardStore stand-in backed by a dict (synthetic)."""

    def __init__(self, W):
        self.W = W

    def get(self, name, dtype=np.float32):
        return self.W[name].astype(dtype)

    def small_weights(self, cfg):
        return {k: v for k, v in self.W.items()
                if not k.endswith('.weight')
                or 'layernorm' in k or 'embed' in k}


@unittest.skipIf(np is None, "numpy not installed")
class EinsumMomentsTests(unittest.TestCase):
    def test_moments_match_032_path(self):
        rng = np.random.default_rng(330)
        cfg, W = tiny_model(rng)
        ids = rng.integers(0, 200, 48)
        ref = F32.moments_forward_fast(W, ids, cfg)
        got = F33.moments_forward_einsum(DictStore(W), ids, cfg)
        self.assertEqual(sorted(ref), sorted(got))
        for name in ref:
            rel = np.abs(ref[name] - got[name]).max() \
                / np.abs(ref[name]).max()
            self.assertLess(float(rel), 1e-4, name)

    def test_mm_matches_matmul(self):
        rng = np.random.default_rng(331)
        a = rng.standard_normal((37, 128)).astype(np.float32)
        wt = rng.standard_normal((128, 96)).astype(np.float32)
        rel = np.abs(F33.mm(a, wt) - a @ wt).max() \
            / np.abs(a @ wt).max()
        self.assertLess(float(rel), 1e-5)


@unittest.skipIf(np is None, "numpy not installed")
class ChunkedNllTests(unittest.TestCase):
    def test_chunked_matches_full_forward(self):
        rng = np.random.default_rng(332)
        cfg, W = tiny_model(rng)

        def linear(name, x):
            return F33.mm(np.ascontiguousarray(x, np.float32),
                          np.ascontiguousarray(W[name].T)) \
                + W[name[:-len('.weight')] + '.bias']

        ids = rng.integers(0, 200, 96)
        for chunk in (16, 32, 96):
            got = F33.chunked_nll(ids, cfg, W, linear, chunk=chunk,
                                  prefixes=(48,))
            logits = F31.forward(ids, cfg, W, linear)
            _, nll = F31.ppl_of(logits, ids)
            _, nll48 = F31.ppl_of(logits[:48], ids[:48])
            self.assertAlmostEqual(got['nll'], nll, places=4)
            self.assertAlmostEqual(got['nll48'], nll48, places=4)
            self.assertEqual(got['terms'], 95)
            self.assertEqual(got['terms48'], 47)


@unittest.skipIf(np is None, "numpy not installed")
class EvalTextTests(unittest.TestCase):
    def test_no_repetition_and_disjoint(self):
        words = F33.EVAL2048.lower().split()
        self.assertGreater(len(words), 1600)

        def shingles(text, n=8):
            w = text.lower().split()
            return {tuple(w[i:i + n]) for i in range(len(w) - n)}

        self.assertFalse(shingles(F33.EVAL2048) & shingles(F.CAL))
        self.assertFalse(shingles(F33.EVAL2048) & shingles(F.EVAL))
        # No 8-word shingle repeats inside the eval text itself.
        sh = [tuple(words[i:i + 8]) for i in range(len(words) - 8)]
        self.assertEqual(len(sh), len(set(sh)))


@unittest.skipIf(np is None, "numpy not installed")
class SmokeTests(unittest.TestCase):
    def test_smoke_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [sys.executable,
                 str(ROOT / "benchmarks" / "feature033.py"),
                 "--smoke", "--out-dir", tmp],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((Path(tmp) / "feature033.json").exists())


if __name__ == "__main__":
    unittest.main()
