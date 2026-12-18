"""Streamed Qwen embedding: exact rows, dedupe, bounded LRU, fail-closed."""

import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_embed import (
    StreamedEmbedding,
    build_embed_evidence,
    embed_tokens,
    embedding_bytes,
)


class TestQwenEmbed(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.vocab, self.hidden = 97, 16
        self.dense = rng.standard_normal((self.vocab, self.hidden)).astype(np.float32)
        self.calls = []

    def provider(self, batch):
        self.calls.append(tuple(batch))
        return self.dense[list(batch)]

    def test_exact_vs_dense_with_repeats_and_chunks(self):
        ids = [3, 3, 90, 0, 3, 90, 41] * 5
        res = embed_tokens(self.provider, ids, vocab_size=self.vocab,
                           hidden_size=self.hidden, chunk_rows=4,
                           max_fetch_rows=2)
        np.testing.assert_array_equal(res.embeddings, self.dense[ids])
        self.assertEqual(res.stats.dense_embed_bytes_materialized, 0)
        self.assertEqual(res.stats.unique_ids, 4)
        # No cache: refetch per chunk, but never a duplicate in a call.
        for call in self.calls:
            self.assertEqual(len(call), len(set(call)))
            self.assertLessEqual(len(call), 2)

    def test_dedupe_fetches_unique_once_with_cache(self):
        ids = [5, 5, 5, 9, 9, 1]
        emb = StreamedEmbedding(self.provider, vocab_size=self.vocab,
                                hidden_size=self.hidden, cache_bytes=1 << 20)
        res = emb.embed(ids)
        np.testing.assert_array_equal(res.embeddings, self.dense[ids])
        self.assertEqual(res.stats.rows_fetched, 3)
        again = emb.embed(ids)
        self.assertEqual(again.stats.rows_fetched, 0)
        self.assertEqual(again.stats.cache_hits, len(ids))

    def test_cache_budget_never_exceeded_and_lru_refetch(self):
        row = self.hidden * 4
        emb = StreamedEmbedding(self.provider, vocab_size=self.vocab,
                                hidden_size=self.hidden, cache_bytes=2 * row,
                                chunk_rows=1)
        res = emb.embed([1, 2, 3, 1])  # 1 evicted by 3, refetched
        np.testing.assert_array_equal(res.embeddings, self.dense[[1, 2, 3, 1]])
        self.assertLessEqual(res.stats.peak_cache_bytes, 2 * row)
        self.assertLessEqual(emb.cache_used_bytes, 2 * row)
        self.assertEqual(res.stats.rows_fetched, 4)

    def test_eviction_does_not_drop_hit_needed_in_same_chunk(self):
        row = self.hidden * 4
        emb = StreamedEmbedding(self.provider, vocab_size=self.vocab,
                                hidden_size=self.hidden, cache_bytes=row,
                                chunk_rows=8)
        emb.embed([7])
        res = emb.embed([8, 7])  # caching 8 would evict 7 mid-chunk
        np.testing.assert_array_equal(res.embeddings, self.dense[[8, 7]])

    def test_oversize_row_served_not_cached(self):
        emb = StreamedEmbedding(self.provider, vocab_size=self.vocab,
                                hidden_size=self.hidden, cache_bytes=8)
        res = emb.embed([4, 4])
        np.testing.assert_array_equal(res.embeddings, self.dense[[4, 4]])
        self.assertEqual(res.stats.rows_not_cached, 1)
        self.assertEqual(emb.cache_used_bytes, 0)

    def test_provider_buffer_mutation_does_not_poison_cache(self):
        buf = np.zeros((1, self.hidden), dtype=np.float32)

        def mutating(batch):
            buf[:] = self.dense[batch[0]]
            return buf

        emb = StreamedEmbedding(mutating, vocab_size=self.vocab,
                                hidden_size=self.hidden, cache_bytes=1 << 20,
                                chunk_rows=1, max_fetch_rows=1)
        first = emb.embed([2])
        buf[:] = 999.0
        second = emb.embed([2])
        np.testing.assert_array_equal(first.embeddings, self.dense[[2]])
        np.testing.assert_array_equal(second.embeddings, self.dense[[2]])

    def test_fp16_provider_rows_widened(self):
        res = embed_tokens(lambda b: self.dense[list(b)].astype(np.float16),
                           [1, 2], vocab_size=self.vocab,
                           hidden_size=self.hidden)
        np.testing.assert_array_equal(
            res.embeddings, self.dense[[1, 2]].astype(np.float16).astype(np.float32))

    def test_fail_closed_ids_and_geometry(self):
        for bad in ([], [-1], [self.vocab], [1.5], ["3"], [True], None, "12"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                embed_tokens(self.provider, bad, vocab_size=self.vocab,
                             hidden_size=self.hidden)
        for kwargs in ({"vocab_size": 0, "hidden_size": 4},
                       {"vocab_size": 4, "hidden_size": -1},
                       {"vocab_size": 4, "hidden_size": 4, "cache_bytes": -1},
                       {"vocab_size": 4, "hidden_size": 4, "chunk_rows": 0}):
            with self.assertRaises(ValueError, msg=repr(kwargs)):
                StreamedEmbedding(self.provider, **kwargs)
        with self.assertRaises(ValueError):
            StreamedEmbedding(None, vocab_size=4, hidden_size=4)

    def test_fail_closed_provider(self):
        bad_providers = (
            lambda b: np.zeros((len(b), self.hidden + 1), dtype=np.float32),
            lambda b: np.zeros((len(b) + 1, self.hidden), dtype=np.float32),
            lambda b: np.zeros((len(b), self.hidden), dtype=np.int32),
            lambda b: np.full((len(b), self.hidden), np.nan, dtype=np.float32),
            lambda b: np.full((len(b), self.hidden), np.inf, dtype=np.float32),
        )
        for bad in bad_providers:
            with self.assertRaises(ValueError):
                embed_tokens(bad, [1, 2], vocab_size=self.vocab,
                             hidden_size=self.hidden)

    def test_real_geometry_bytes_and_evidence_gate(self):
        cfg = QwenConfig()
        self.assertEqual(embedding_bytes(cfg), 152064 * 3584 * 2)
        ev = build_embed_evidence()
        self.assertEqual(ev["gate"]["verdict"], "PASSOU")
        self.assertEqual(ev["max_abs_err"], 0.0)
        self.assertEqual(ev["downloaded_bytes"], 0)
        self.assertEqual(ev["final_go"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
