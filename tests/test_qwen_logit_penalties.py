import math
import random
import unittest

from hpsi.qwen_logit_penalties import SparseLogitPenalties


def dense_reference(vocab, history, logits, rep, freq, pres, ngram):
    counts = {}
    for t in history:
        counts[t] = counts.get(t, 0) + 1
    out = list(logits)
    for t, c in counts.items():
        v = out[t]
        if rep != 1.0:
            v = v / rep if v > 0 else v * rep
        out[t] = v - freq * c - pres
    if ngram and len(history) >= ngram:
        suffix = history[-(ngram - 1):]
        for i in range(len(history) - ngram + 1):
            if history[i:i + ngram - 1] == suffix:
                out[history[i + ngram - 1]] = -math.inf
    return out


class TestSparseLogitPenalties(unittest.TestCase):
    def make(self, **kw):
        kw.setdefault("enabled", True)
        return SparseLogitPenalties(kw.pop("vocab_size", 64), **kw)

    def test_opt_in_and_validation(self):
        with self.assertRaises(ValueError):
            SparseLogitPenalties(64)
        for bad in (dict(vocab_size=0), dict(repetition_penalty=0.0),
                    dict(repetition_penalty=math.inf),
                    dict(frequency_penalty=math.nan),
                    dict(no_repeat_ngram_size=1),
                    dict(no_repeat_ngram_size=8, max_history_tokens=4),
                    dict(max_history_tokens=0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                self.make(**bad)

    def test_exact_vs_dense_random_tiled(self):
        rng = random.Random(20261218)
        vocab, history = 257, [rng.randrange(257) for _ in range(300)]
        logits = [rng.uniform(-5, 5) for _ in range(vocab)]
        kw = dict(repetition_penalty=1.3, frequency_penalty=0.2,
                  presence_penalty=0.1, no_repeat_ngram_size=3)
        p = self.make(vocab_size=vocab, **kw)
        p.observe_many(history)
        expected = dense_reference(vocab, history, logits, 1.3, 0.2, 0.1, 3)
        got = []
        for start in range(0, vocab, 32):  # uneven last tile
            got += p.apply_tile(start, logits[start:start + 32])
        self.assertEqual(got, expected)

    def test_repetition_sign_and_ban_wins(self):
        p = self.make(repetition_penalty=2.0, no_repeat_ngram_size=2)
        p.observe_many([5, 6, 5])  # suffix [5] bans 6
        out = p.apply_tile(0, [1.0] * 5 + [4.0, -4.0] + [0.0] * 57)
        self.assertEqual(out[5], 2.0)
        self.assertEqual(out[6], -math.inf)  # ban over penalty
        p2 = self.make(repetition_penalty=2.0)
        p2.observe(6)
        self.assertEqual(p2.apply_tile(6, [-4.0]), [-8.0])

    def test_untouched_bit_identical_and_input_not_mutated(self):
        p = self.make(frequency_penalty=1.0)
        p.observe(10)
        tile = [0.1, -0.0, 3.5]
        out = p.apply_tile(0, tile)
        self.assertEqual(out, tile)
        self.assertEqual(tile, [0.1, -0.0, 3.5])

    def test_window_eviction_counts_and_ngram(self):
        p = self.make(max_history_tokens=3, no_repeat_ngram_size=2,
                      frequency_penalty=1.0)
        p.observe_many([1, 2, 1, 2])  # retained [2,1,2]
        self.assertEqual((p.history_len, p.count(1), p.count(2)), (3, 1, 2))
        self.assertEqual(p.banned_tokens(), frozenset({1}))
        p.observe(9)  # retained [1,2,9]; old bigram [2,1] evicted
        self.assertEqual(p.banned_tokens(), frozenset())

    def test_fail_closed_atomic(self):
        p = self.make(frequency_penalty=1.0)
        p.observe_many([1, 2])
        with self.assertRaises(ValueError):
            p.observe_many([3, 999])
        self.assertEqual((p.history_len, p.count(3)), (2, 0))
        for start, tile in ((-1, [0.0]), (63, [0.0, 0.0]),
                            (0, [math.inf]), (0, [math.nan]), (0, ["x"])):
            with self.assertRaises(ValueError):
                p.apply_tile(start, tile)
        self.assertEqual(p.apply_tile(0, [2.0, 2.0, 2.0]), [2.0, 1.0, 1.0])

    def test_empty_tile_and_reset(self):
        p = self.make(presence_penalty=0.5)
        p.observe(0)
        self.assertEqual(p.apply_tile(64, []), [])
        p.reset()
        self.assertEqual((p.history_len, p.unique_tokens), (0, 0))
        self.assertEqual(p.apply_tile(0, [1.0]), [1.0])

    def test_touched_is_sparse_not_vocab(self):
        p = self.make(vocab_size=100_000, frequency_penalty=0.1)
        p.observe_many(range(50))
        for start in range(0, 100_000, 4096):
            p.apply_tile(start, [0.0] * min(4096, 100_000 - start))
        self.assertEqual(p.stats()["touched_total"], 50)
        self.assertEqual(p.stats()["dense_float32_bytes"], 400_000)


if __name__ == "__main__":
    unittest.main()
