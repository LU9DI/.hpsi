"""GQA KV cache / incremental decode regression (synthetic only).

Regression target: the Qwen path was full-sequence only, so one-token
decode re-projected Q/K/V for the whole prefix every step and
``gqa_attention`` materialized KV heads repeated to all Q heads (7x
on Qwen2.5-7B).  No weights downloaded, no real-model claim; gate
pre-declared in hpsi.qwen_kv_cache (max_abs_err<=1e-5, KV saving
>=4x and projected-token reduction >=4x on the evidence shape,
expanded KV bytes=0).
"""

import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig, forward_layer, gqa_attention
from hpsi.qwen_kv_cache import (
    DecodeStats,
    GQAKVCache,
    build_kv_cache_evidence,
    decode_attention_step,
    forward_layer_decode_step,
    forward_layer_prefill,
    kv_cache_bytes,
    prefill_attention,
)
from tests.test_qwen_adapter import SMALL, make_weights


def synth_x(seq=12, seed=5):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((seq, SMALL.hidden_size)).astype(np.float32)


class TestCachedAttention(unittest.TestCase):
    def test_prefill_then_decode_matches_full_sequence(self):
        x, w = synth_x(), make_weights()
        ref = gqa_attention(x, w, SMALL)
        cache = GQAKVCache(SMALL, max_seq=len(x))
        stats = DecodeStats()
        rows = [prefill_attention(x[:7], w, SMALL, cache, stats=stats)]
        for i in range(7, len(x)):
            rows.append(decode_attention_step(
                x[i], w, SMALL, cache, stats=stats,
                position=i)[None, :])
        np.testing.assert_allclose(
            np.concatenate(rows), ref, rtol=1e-5, atol=1e-6)
        self.assertEqual(cache.length, len(x))
        self.assertEqual(stats.tokens_projected, len(x))
        self.assertEqual(stats.expanded_kv_bytes_materialized, 0)
        self.assertEqual(stats.cache_used_bytes,
                         kv_cache_bytes(SMALL, len(x)))
        self.assertEqual(stats.cache_capacity_bytes, cache.capacity_bytes)

    def test_chunked_prefill_and_decode_from_empty(self):
        x, w = synth_x(), make_weights()
        ref = gqa_attention(x, w, SMALL)
        cache = GQAKVCache(SMALL, max_seq=len(x))
        rows = [prefill_attention(x[:5], w, SMALL, cache),
                prefill_attention(x[5:9], w, SMALL, cache)]
        rows += [decode_attention_step(x[i], w, SMALL, cache)[None, :]
                 for i in range(9, len(x))]
        np.testing.assert_allclose(
            np.concatenate(rows), ref, rtol=1e-5, atol=1e-6)
        # Decode as the very first token (empty cache) also matches.
        solo = GQAKVCache(SMALL, max_seq=1)
        np.testing.assert_allclose(
            decode_attention_step(x[0], w, SMALL, solo), ref[0],
            rtol=1e-5, atol=1e-6)

    def test_layer_prefill_decode_matches_forward_layer(self):
        x, w = synth_x(), make_weights()
        ref = forward_layer(x, w, SMALL)
        cache = GQAKVCache(SMALL, max_seq=len(x))
        stats = DecodeStats()
        rows = [forward_layer_prefill(x[:7], w, SMALL, cache,
                                      block_size=16, stats=stats)]
        for i in range(7, len(x)):
            rows.append(forward_layer_decode_step(
                x[i], w, SMALL, cache, block_size=16, stats=stats,
                position=i)[None, :])
        np.testing.assert_allclose(
            np.concatenate(rows), ref, rtol=1e-5, atol=1e-6)
        self.assertEqual(stats.tokens_projected, len(x))
        self.assertEqual(stats.expanded_kv_bytes_materialized, 0)

    def test_real_7b_kv_byte_accounting(self):
        cfg = QwenConfig()  # 28 layers, 28 Q / 4 KV heads, head_dim 128
        per_token = kv_cache_bytes(cfg, 1, layers=cfg.num_hidden_layers)
        self.assertEqual(per_token, 28 * 2 * 4 * 128 * 4)
        ctx8192_bf16 = kv_cache_bytes(
            cfg, 8192, layers=cfg.num_hidden_layers, itemsize=2)
        self.assertEqual(ctx8192_bf16, 28 * 2 * 4 * 8192 * 128 * 2)
        # GQA cache is exactly gqa_group (7x) smaller than MHA layout.
        mha = 28 * 2 * 28 * 8192 * 128 * 2
        self.assertEqual(mha // ctx8192_bf16, cfg.gqa_group)
        with self.assertRaises(ValueError):
            kv_cache_bytes(cfg, 0)


class TestFailClosed(unittest.TestCase):
    def test_overflow_and_position_mismatch_leave_cache_untouched(self):
        x, w = synth_x(seq=4), make_weights()
        cache = GQAKVCache(SMALL, max_seq=3)
        prefill_attention(x[:3], w, SMALL, cache)
        keys_before = cache.keys().copy()
        with self.assertRaises(ValueError):  # overflow by one token
            decode_attention_step(x[3], w, SMALL, cache)
        with self.assertRaises(ValueError):  # wrong absolute position
            decode_attention_step(x[3], w, SMALL, cache, position=0)
        self.assertEqual(cache.length, 3)
        np.testing.assert_array_equal(cache.keys(), keys_before)
        with self.assertRaises(ValueError):  # prefill block too large
            prefill_attention(x, w, SMALL, GQAKVCache(SMALL, max_seq=3))

    def test_bad_inputs_fail_closed_and_reset_reuses(self):
        x, w = synth_x(seq=4), make_weights()
        cache = GQAKVCache(SMALL, max_seq=4)
        bad = x.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            prefill_attention(bad, w, SMALL, cache)
        with self.assertRaises(ValueError):  # non-float32 refused
            prefill_attention(x.astype(np.float64), w, SMALL, cache)
        with self.assertRaises(ValueError):  # wrong hidden size
            decode_attention_step(np.zeros(8, np.float32), w, SMALL, cache)
        with self.assertRaises(ValueError):  # two tokens is not a step
            decode_attention_step(x[:2], w, SMALL, cache)
        with self.assertRaises(ValueError):
            GQAKVCache(SMALL, max_seq=0)
        self.assertEqual(cache.length, 0)  # nothing was appended
        prefill_attention(x, w, SMALL, cache)
        self.assertEqual(cache.used_bytes, cache.capacity_bytes)
        cache.reset()
        self.assertEqual((cache.length, cache.used_bytes), (0, 0))
        out = decode_attention_step(x[0], w, SMALL, cache)
        np.testing.assert_allclose(
            out, gqa_attention(x[:1], w, SMALL)[0], rtol=1e-5, atol=1e-6)

    def test_evidence_manifest_gate_and_reproducible_hashes(self):
        ev = build_kv_cache_evidence()
        self.assertEqual(ev["gate"]["verdict"], "PASSOU")
        self.assertLessEqual(ev["max_abs_err"], 1e-5)
        self.assertGreaterEqual(ev["kv_saving_x"], 4.0)
        self.assertGreaterEqual(ev["projected_reduction_x"], 4.0)
        self.assertEqual(ev["expanded_kv_bytes_materialized"], 0)
        self.assertEqual(ev["tokens_projected_cached"], 32)
        self.assertEqual(ev["downloaded_bytes"], 0)
        self.assertEqual(ev["final_go"], "BLOCKED")
        again = build_kv_cache_evidence()
        self.assertEqual(ev["sha256"], again["sha256"])
        self.assertEqual(ev["max_abs_err"], again["max_abs_err"])


if __name__ == "__main__":
    unittest.main()
