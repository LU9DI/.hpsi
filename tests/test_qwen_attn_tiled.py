"""Tiled GQA attention vs dense oracle (synthetic, no download)."""
import math
import unittest

import numpy as np

from hpsi.qwen_attn_tiled import (TiledAttnStats, dense_score_bytes,
                                  tiled_gqa_attention)


def oracle(q, k, v, *, causal=True, q_start=0, window=None):
    heads, sq, hd = q.shape
    kv_heads, skv, _ = k.shape
    group = heads // kv_heads
    kk = np.repeat(k, group, axis=0)
    vv = np.repeat(v, group, axis=0)
    scores = np.einsum("hqd,hkd->hqk", q, kk) / math.sqrt(hd)
    pos = q_start + np.arange(sq)
    key = np.arange(skv)
    if causal:
        scores = np.where(key[None, None, :] > pos[None, :, None], -np.inf, scores)
    if window is not None:
        scores = np.where(key[None, None, :] <= pos[None, :, None] - window,
                          -np.inf, scores)
    scores = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=-1, keepdims=True)
    return np.einsum("hqk,hkd->hqd", p, vv).astype(np.float32)


def make(rng, heads=8, kv=2, sq=37, skv=37, hd=16, scale=1.0):
    f = lambda *s: (rng.standard_normal(s) * scale).astype(np.float32)
    return f(heads, sq, hd), f(kv, skv, hd), f(kv, skv, hd)


class TiledAttnTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20261218)

    def check(self, q, k, v, **kw):
        got = tiled_gqa_attention(q, k, v, **kw)
        want = oracle(q, k, v, causal=kw.get("causal", True),
                      q_start=kw.get("q_start", 0), window=kw.get("window"))
        self.assertEqual(got.dtype, np.float32)
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
        return got

    def test_causal_gqa_matches_oracle(self):
        self.check(*make(self.rng), q_block=8, kv_block=8)

    def test_block_size_invariance(self):
        q, k, v = make(self.rng)
        a = tiled_gqa_attention(q, k, v, q_block=1, kv_block=1)
        b = tiled_gqa_attention(q, k, v, q_block=64, kv_block=64)
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_decode_single_query_against_prefix(self):
        q, k, v = make(self.rng, sq=1, skv=128)
        self.check(q, k, v, q_start=127, q_block=1, kv_block=16)

    def test_chunked_prefill_offset(self):
        q, k, v = make(self.rng, sq=16, skv=64)
        self.check(q, k, v, q_start=48, q_block=5, kv_block=7)

    def test_sliding_window(self):
        q, k, v = make(self.rng, sq=64, skv=64)
        self.check(q, k, v, window=8, q_block=8, kv_block=8)

    def test_non_causal(self):
        q, k, v = make(self.rng)
        self.check(q, k, v, causal=False, q_block=4, kv_block=9)

    def test_large_logits_stable(self):
        q, k, v = make(self.rng, scale=30.0)
        self.check(q, k, v, q_block=8, kv_block=8)

    def test_stats_peak_tile_bounded_dense_zero(self):
        q, k, v = make(self.rng, heads=28, kv=4, sq=512, skv=512, hd=128)
        st = TiledAttnStats()
        tiled_gqa_attention(q, k, v, q_block=64, kv_block=64, stats=st)
        self.assertEqual(st.dense_scores_bytes_materialized, 0)
        self.assertLessEqual(st.peak_score_tile_bytes, 7 * 64 * 64 * 4)
        self.assertGreater(st.tiles_skipped_masked, 0)
        self.assertEqual(dense_score_bytes(28, 32768, 32768),
                         28 * 32768 * 32768 * 4)

    def test_fail_closed(self):
        q, k, v = make(self.rng)
        bad = [
            (q.astype(np.float64), k, v, {}),
            (q, k, v[:, :10], {}),
            (q[:7], k, v, {}),                      # 7 % 2 != 0
            (q, k, v, {"q_block": 0}),
            (q, k, v, {"kv_block": True}),
            (q, k, v, {"q_start": -1}),
            (q, k, v, {"window": 0}),
            (q, k, v, {"causal": 1}),
        ]
        for args in bad:
            with self.assertRaises(ValueError):
                tiled_gqa_attention(args[0], args[1], args[2], **args[3])
        q2, k2, v2 = make(self.rng, sq=4, skv=16)
        with self.assertRaises(ValueError):  # window leaves no visible key
            tiled_gqa_attention(q2, k2, v2, q_start=100, window=4)
        qnan = q.copy(); qnan[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            tiled_gqa_attention(qnan, k, v)


if __name__ == "__main__":
    unittest.main()
