"""Greedy generation loop vs full-sequence oracle (synthetic only)."""

import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig, forward_layer, rms_norm
from hpsi.qwen_generate import (
    build_generate_evidence,
    generate_greedy,
    synthetic_model,
)

CFG = QwenConfig(hidden_size=64, intermediate_size=128,
                 num_hidden_layers=3, num_attention_heads=8,
                 num_key_value_heads=2, vocab_size=512)
PROMPT = [3, 17, 17, 42, 256, 3, 511, 0, 99, 128, 7, 7, 7]


def oracle_tokens(cfg, layers, dense_embed, dense_head, norm_w,
                  prompt, max_new, eos_id=None):
    """Naive loop: full-sequence forward over the whole prefix."""
    ids = list(prompt)
    out = []
    for _ in range(max_new):
        hidden = dense_embed[ids].astype(np.float32)
        for w in layers:
            hidden = forward_layer(hidden, w, cfg)
        normed = rms_norm(hidden[-1], norm_w, cfg.rms_norm_eps)
        token = int(np.argmax(dense_head @ normed))
        out.append(token)
        ids.append(token)
        if eos_id is not None and token == eos_id:
            break
    return tuple(out)


class TestGenerateGreedy(unittest.TestCase):
    def setUp(self):
        (self.layers, self.embed_p, self.head_p, self.norm_w,
         self.dense_embed, self.dense_head) = synthetic_model(CFG)

    def run_loop(self, **kw):
        kw.setdefault("max_new_tokens", 16)
        return generate_greedy(
            CFG, self.layers, embed_provider=self.embed_p,
            lm_head_provider=self.head_p, final_norm_weight=self.norm_w,
            prompt_ids=PROMPT, tile_rows=64, **kw)

    def test_matches_full_sequence_oracle(self):
        expected = oracle_tokens(CFG, self.layers, self.dense_embed,
                                 self.dense_head, self.norm_w, PROMPT, 16)
        result = self.run_loop(prefill_chunk=4)
        self.assertEqual(result.token_ids, expected)
        self.assertEqual(result.stats.generated_tokens, 16)
        self.assertEqual(result.stats.decode_steps, 15)
        self.assertEqual(result.stats.dense_materialized_bytes, 0)
        self.assertEqual(result.stats.downloaded_bytes, 0)

    def test_prefill_chunk_invariance(self):
        whole = self.run_loop(prefill_chunk=len(PROMPT)).token_ids
        for chunk in (1, 2, 5, 13, 100):
            self.assertEqual(self.run_loop(prefill_chunk=chunk).token_ids,
                             whole)

    def test_single_token_prompt_and_generation(self):
        result = generate_greedy(
            CFG, self.layers, embed_provider=self.embed_p,
            lm_head_provider=self.head_p, final_norm_weight=self.norm_w,
            prompt_ids=[9], max_new_tokens=1)
        expected = oracle_tokens(CFG, self.layers, self.dense_embed,
                                 self.dense_head, self.norm_w, [9], 1)
        self.assertEqual(result.token_ids, expected)
        self.assertEqual(result.stats.decode_steps, 0)
        self.assertEqual(result.stats.prefill_chunks, 1)

    def test_eos_stops_and_is_included(self):
        full = self.run_loop(prefill_chunk=4).token_ids
        eos = full[2]
        result = self.run_loop(prefill_chunk=4, eos_id=eos)
        self.assertTrue(result.stats.stopped_on_eos)
        self.assertEqual(result.token_ids[-1], eos)
        self.assertLessEqual(len(result.token_ids), 3)
        self.assertEqual(
            result.token_ids,
            oracle_tokens(CFG, self.layers, self.dense_embed,
                          self.dense_head, self.norm_w, PROMPT, 16,
                          eos_id=eos))

    def test_stats_accounting(self):
        result = self.run_loop(prefill_chunk=4)
        stats = result.stats
        self.assertEqual(stats.prompt_tokens, len(PROMPT))
        self.assertEqual(stats.prefill_chunks, 4)  # ceil(13/4)
        self.assertEqual(stats.layers, CFG.num_hidden_layers)
        # One lm_head pass per generated token, ceil(512/64) tiles each.
        self.assertEqual(stats.lm_head_tiles_read, 16 * 8)
        self.assertLessEqual(stats.lm_head_peak_tile_bytes, 64 * 64 * 4)
        # Cache holds prompt + decoded generated tokens (last excluded).
        per_token = (CFG.num_key_value_heads * CFG.head_dim * 4 * 2
                     * CFG.num_hidden_layers)
        self.assertEqual(stats.kv_used_bytes,
                         (len(PROMPT) + 15) * per_token)
        self.assertGreaterEqual(stats.kv_capacity_bytes,
                                stats.kv_used_bytes)
        # Repeated prompt ids (17, 3, 7) dedupe through the LRU cache.
        self.assertGreater(stats.embed_cache_hits, 0)
        self.assertLess(stats.embed_rows_fetched,
                        len(PROMPT) + stats.decode_steps)

    def test_deterministic(self):
        self.assertEqual(self.run_loop().token_ids,
                         self.run_loop().token_ids)

    def test_fail_closed_before_provider_calls(self):
        calls = []

        def spy_embed(batch):
            calls.append(("embed", batch))
            return self.embed_p(batch)

        def spy_head(start, end):
            calls.append(("head", start, end))
            return self.head_p(start, end)

        bad_kwargs = [
            dict(prompt_ids=[]),
            dict(prompt_ids=[CFG.vocab_size]),
            dict(prompt_ids=[-1]),
            dict(prompt_ids=[1.5]),
            dict(prompt_ids="abc"),
            dict(max_new_tokens=0),
            dict(max_new_tokens=True),
            dict(prefill_chunk=0),
            dict(eos_id=CFG.vocab_size),
            dict(tile_rows=0),
        ]
        for bad in bad_kwargs:
            kw = dict(prompt_ids=PROMPT, max_new_tokens=4)
            kw.update(bad)
            with self.assertRaises(ValueError, msg=str(bad)):
                generate_greedy(
                    CFG, self.layers, embed_provider=spy_embed,
                    lm_head_provider=spy_head,
                    final_norm_weight=self.norm_w, **kw)
        with self.assertRaises(ValueError):  # wrong layer count
            generate_greedy(
                CFG, self.layers[:-1], embed_provider=spy_embed,
                lm_head_provider=spy_head, final_norm_weight=self.norm_w,
                prompt_ids=PROMPT, max_new_tokens=4)
        with self.assertRaises(ValueError):  # bad final norm
            generate_greedy(
                CFG, self.layers, embed_provider=spy_embed,
                lm_head_provider=spy_head,
                final_norm_weight=np.ones(3, dtype=np.float32),
                prompt_ids=PROMPT, max_new_tokens=4)
        self.assertEqual(calls, [])

    def test_evidence_builder_passes(self):
        evidence = build_generate_evidence()
        self.assertEqual(evidence["verdict"], "PASSOU")
        self.assertTrue(evidence["synthetic"])
        self.assertEqual(evidence["downloaded_bytes"], 0)
        self.assertTrue(evidence["chunk_invariance"])
        self.assertEqual(evidence["dense_materialized_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
