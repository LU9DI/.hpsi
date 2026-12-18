"""Streamed lm_head + fused sampler: exactness vs dense reference.

Synthetic only, downloaded_bytes=0.  The dense reference here is a
test oracle on reduced geometry; the module under test never
materializes the full head or the full logits vector.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_lm_head import (
    final_norm_greedy,
    greedy_streamed,
    lm_head_bytes,
    sample_streamed,
    topk_streamed,
)

VOCAB, HIDDEN = 5000, 128


def make(seed=7):
    rng = np.random.default_rng(seed)
    head = (rng.standard_normal((VOCAB, HIDDEN)) / math.sqrt(HIDDEN)
            ).astype(np.float32)
    hidden = rng.standard_normal(HIDDEN).astype(np.float32)
    return head, hidden


def provider_of(head):
    return lambda start, end: head[start:end]


class TopKTests(unittest.TestCase):
    def test_greedy_and_topk_match_dense(self):
        head, hidden = make()
        ref = head @ hidden
        order = np.lexsort((np.arange(VOCAB), -ref))
        for tile_rows in (1, 7, 1024, VOCAB, VOCAB + 5):
            top = topk_streamed(provider_of(head), hidden,
                                vocab_size=VOCAB, k=32,
                                tile_rows=tile_rows)
            self.assertEqual(top.token_ids,
                             tuple(int(i) for i in order[:32]))
            np.testing.assert_allclose(top.logits, ref[order[:32]],
                                       rtol=0, atol=1e-6)
            self.assertEqual(top.stats.dense_head_bytes_materialized, 0)
            self.assertEqual(top.stats.full_logits_bytes_materialized, 0)
            self.assertLessEqual(top.stats.peak_logits_bytes,
                                 min(tile_rows, VOCAB) * 4)
        greedy = greedy_streamed(provider_of(head), hidden,
                                 vocab_size=VOCAB, tile_rows=333)
        self.assertEqual(greedy.token_ids[0], int(np.argmax(ref)))

    def test_ties_break_to_lower_id(self):
        head = np.zeros((64, 8), dtype=np.float32)
        head[40] = 1.0
        head[9] = 1.0
        hidden = np.ones(8, dtype=np.float32)
        top = topk_streamed(provider_of(head), hidden, vocab_size=64,
                            k=3, tile_rows=16)
        self.assertEqual(top.token_ids[:2], (9, 40))

    def test_bias_and_banned_sparse(self):
        head, hidden = make()
        ref = head @ hidden
        best = int(np.argmax(ref))
        top = greedy_streamed(provider_of(head), hidden,
                              vocab_size=VOCAB, tile_rows=512,
                              banned=[best])
        ref2 = ref.copy()
        ref2[best] = -np.inf
        self.assertEqual(top.token_ids[0], int(np.argmax(ref2)))
        boosted = greedy_streamed(provider_of(head), hidden,
                                  vocab_size=VOCAB, tile_rows=512,
                                  logit_bias={123: 100.0})
        self.assertEqual(boosted.token_ids[0], 123)

    def test_fp16_tiles(self):
        head, hidden = make()
        head16 = head.astype(np.float16)
        top = greedy_streamed(provider_of(head16), hidden,
                              vocab_size=VOCAB, tile_rows=256)
        ref = head16.astype(np.float32) @ hidden
        self.assertEqual(top.token_ids[0], int(np.argmax(ref)))


class SampleTests(unittest.TestCase):
    def test_full_distribution_matches_dense_cdf(self):
        head, hidden = make()
        ref = (head @ hidden).astype(np.float64)
        for seed in range(20):
            got = sample_streamed(provider_of(head), hidden,
                                  vocab_size=VOCAB, seed=seed,
                                  temperature=0.7, tile_rows=777)
            # Replay the same uniform draw against the dense CDF.
            draw = float(np.random.default_rng(seed).random())
            scaled = ref / 0.7
            probs = np.exp(scaled - scaled.max())
            probs /= probs.sum()
            want = int(np.searchsorted(np.cumsum(probs), draw,
                                       side="left"))
            want = min(want, VOCAB - 1)
            self.assertEqual(got.token_id, want)
            self.assertAlmostEqual(got.logprob, math.log(probs[want]),
                                   places=9)
            self.assertEqual(got.stats.passes, 2)
            self.assertEqual(got.stats.full_logits_bytes_materialized, 0)

    def test_topk_and_topp_within_candidates(self):
        head, hidden = make()
        ref = (head @ hidden).astype(np.float64)
        order = np.lexsort((np.arange(VOCAB), -ref))
        for seed in range(10):
            got = sample_streamed(provider_of(head), hidden,
                                  vocab_size=VOCAB, seed=seed,
                                  temperature=0.3, top_k=500, top_p=0.9,
                                  tile_rows=512)
            self.assertIn(got.token_id, [int(i) for i in order[:500]])
        # Deterministic for a fixed seed.
        a = sample_streamed(provider_of(head), hidden, vocab_size=VOCAB,
                            seed=42, top_k=10, tile_rows=512)
        b = sample_streamed(provider_of(head), hidden, vocab_size=VOCAB,
                            seed=42, top_k=10, tile_rows=512)
        self.assertEqual(a.token_id, b.token_id)

    def test_topp_fails_closed_when_cap_too_small(self):
        head, hidden = make()
        with self.assertRaises(ValueError):
            sample_streamed(provider_of(head), hidden, vocab_size=VOCAB,
                            seed=1, temperature=5.0, top_k=2, top_p=0.99,
                            tile_rows=512)

    def test_low_temperature_approaches_greedy(self):
        head, hidden = make()
        greedy = greedy_streamed(provider_of(head), hidden,
                                 vocab_size=VOCAB, tile_rows=512)
        for seed in range(5):
            got = sample_streamed(provider_of(head), hidden,
                                  vocab_size=VOCAB, seed=seed,
                                  temperature=1e-4, tile_rows=512)
            self.assertEqual(got.token_id, greedy.token_ids[0])


class FailClosedTests(unittest.TestCase):
    def test_bad_inputs_raise(self):
        head, hidden = make()
        p = provider_of(head)
        with self.assertRaises(ValueError):  # k > vocab
            topk_streamed(p, hidden, vocab_size=VOCAB, k=VOCAB + 1)
        with self.assertRaises(ValueError):  # non-finite hidden
            bad = hidden.copy()
            bad[0] = np.nan
            greedy_streamed(p, bad, vocab_size=VOCAB)
        with self.assertRaises(ValueError):  # wrong tile shape
            greedy_streamed(lambda s, e: head[s:e - 1], hidden,
                            vocab_size=VOCAB, tile_rows=100)
        with self.assertRaises(ValueError):  # non-finite tile
            def poisoned(s, e):
                tile = head[s:e].copy()
                if s == 0:
                    tile[0, 0] = np.inf
                return tile
            greedy_streamed(poisoned, hidden, vocab_size=VOCAB,
                            tile_rows=100)
        with self.assertRaises(ValueError):  # bias id out of range
            greedy_streamed(p, hidden, vocab_size=VOCAB,
                            logit_bias={VOCAB: 1.0})
        with self.assertRaises(ValueError):  # banned whole vocab
            greedy_streamed(p, hidden, vocab_size=4, banned=[0, 1, 2, 3])
        with self.assertRaises(ValueError):  # temperature <= 0
            sample_streamed(p, hidden, vocab_size=VOCAB, seed=1,
                            temperature=0.0)
        with self.assertRaises(ValueError):  # top_p without cap
            sample_streamed(p, hidden, vocab_size=VOCAB, seed=1,
                            top_p=0.9)
        with self.assertRaises(ValueError):  # seed not int
            sample_streamed(p, hidden, vocab_size=VOCAB, seed="x")

    def test_provider_mutation_between_passes_refused(self):
        head, hidden = make()
        state = {"passes": 0}

        def mutating(start, end):
            if start == 0:
                state["passes"] += 1
            if state["passes"] >= 2:
                return np.zeros((end - start, HIDDEN), dtype=np.float32)
            return head[start:end]

        with self.assertRaises(ValueError):
            sample_streamed(mutating, hidden, vocab_size=VOCAB, seed=3,
                            temperature=0.01, tile_rows=512)


class GeometryTests(unittest.TestCase):
    def test_final_norm_greedy_and_bytes(self):
        cfg = QwenConfig(hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, vocab_size=1000)
        rng = np.random.default_rng(3)
        head = (rng.standard_normal((1000, 64)) / 8).astype(np.float32)
        hidden = rng.standard_normal(64).astype(np.float32)
        weight = np.ones(64, dtype=np.float32)
        got = final_norm_greedy(provider_of(head), hidden, weight, cfg,
                                tile_rows=128)
        from hpsi.qwen_adapter import rms_norm
        ref = head @ rms_norm(hidden, weight, cfg.rms_norm_eps)
        self.assertEqual(got.token_ids[0], int(np.argmax(ref)))
        self.assertEqual(lm_head_bytes(QwenConfig()),
                         152064 * 3584 * 2)


if __name__ == "__main__":
    unittest.main()
