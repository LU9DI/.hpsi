import math
import random
import unittest

from hpsi.streaming_logprob import (
    CorpusScore,
    StreamingLogprobError,
    score_position,
    score_positions,
)


def tiles_of(row, size, order=None):
    tiles = [(i, row[i:i + size]) for i in range(0, len(row), size)]
    return [tiles[i] for i in order] if order else tiles


def dense(row, target):
    m = max(row)
    lse = m + math.log(math.fsum(math.exp(x - m) for x in row))
    return lse, row[target] - lse


class ScorePositionTests(unittest.TestCase):
    def test_matches_dense_random(self):
        rng = random.Random(20261218)
        for vocab, size in [(1, 1), (7, 3), (128, 16), (1000, 333)]:
            row = [rng.uniform(-8, 8) for _ in range(vocab)]
            target = rng.randrange(vocab)
            got = score_position(tiles_of(row, size), vocab_size=vocab, target_id=target)
            lse, lp = dense(row, target)
            self.assertAlmostEqual(got.logsumexp, lse, places=12)
            self.assertAlmostEqual(got.logprob, lp, places=12)
            self.assertAlmostEqual(got.nll, -lp, places=12)
            self.assertEqual(got.dense_logits_materialized, 0)
            self.assertIsNone(got.rank_strictly_greater)

    def test_tile_order_and_size_invariance(self):
        rng = random.Random(7)
        row = [rng.uniform(-5, 5) for _ in range(96)]
        base = score_position(tiles_of(row, 32), vocab_size=96, target_id=50)
        shuffled = score_position(
            tiles_of(row, 32, order=[2, 0, 1]), vocab_size=96, target_id=50)
        uneven = score_position(
            [(0, row[:1]), (1, row[1:95]), (95, row[95:])],
            vocab_size=96, target_id=50)
        for other in (shuffled, uneven):
            self.assertAlmostEqual(other.logprob, base.logprob, places=12)

    def test_generator_tiles_single_pass(self):
        row = [0.0, 1.0, 2.0, 3.0]
        gen = ((i, row[i:i + 2]) for i in range(0, 4, 2))
        got = score_position(gen, vocab_size=4, target_id=3)
        self.assertAlmostEqual(got.logprob, dense(row, 3)[1], places=12)
        self.assertEqual(got.tiles_seen, 2)

    def test_extreme_logits_no_overflow(self):
        row = [1000.0, 999.0, -1000.0]
        got = score_position(tiles_of(row, 2), vocab_size=3, target_id=1)
        self.assertTrue(math.isfinite(got.logprob))
        self.assertAlmostEqual(got.logprob, -1.0 - math.log1p(math.exp(-1.0)), places=12)

    def test_uniform_row(self):
        got = score_position([(0, [2.5] * 10)], vocab_size=10, target_id=4)
        self.assertAlmostEqual(got.nll, math.log(10), places=12)

    def test_rank_with_known_target_logit(self):
        row = [1.0, 3.0, 3.0, -1.0, 3.0]
        got = score_position(tiles_of(row, 2), vocab_size=5, target_id=1,
                             target_logit=3.0)
        self.assertEqual(got.rank_strictly_greater, 0)
        self.assertEqual(got.ties, 2)
        got2 = score_position(tiles_of(row, 2), vocab_size=5, target_id=0,
                              target_logit=1.0)
        self.assertEqual((got2.rank_strictly_greater, got2.ties), (3, 0))

    def test_known_target_logit_mismatch_fails(self):
        with self.assertRaises(StreamingLogprobError):
            score_position([(0, [1.0, 2.0])], vocab_size=2, target_id=0,
                           target_logit=9.0)

    def test_fail_closed_geometry(self):
        bad = [
            ([(0, [1.0])], 2, 0),            # incomplete coverage
            ([(0, [1.0, 2.0]), (1, [3.0])], 2, 0),  # overlap
            ([(0, [1.0, 2.0, 3.0])], 2, 0),  # overrun
            ([(-1, [1.0, 2.0])], 2, 0),      # negative start
            ([(0, [])], 1, 0),                # empty tile
            ([], 1, 0),                       # no tiles
            ([(0, [1.0])], 1, 1),             # target out of range
            ([(0, [1.0])], 0, 0),             # vocab 0
            ([(0, [1.0])], 1, True),          # bool target
            ([(0, "ab")], 2, 0),              # string values
        ]
        for tiles, vocab, target in bad:
            with self.subTest(tiles=tiles, vocab=vocab, target=target):
                with self.assertRaises(StreamingLogprobError):
                    score_position(tiles, vocab_size=vocab, target_id=target)

    def test_fail_closed_values(self):
        for vals in ([float("nan")], [float("inf")], [True], ["1.0"], [None]):
            with self.subTest(vals=vals):
                with self.assertRaises(StreamingLogprobError):
                    score_position([(0, vals)], vocab_size=1, target_id=0)


class CorpusTests(unittest.TestCase):
    def test_aggregate_and_ignore(self):
        rows = [[0.0, 0.0], [2.0, 0.0], [9.0, 9.0]]
        positions = [([(0, r)], t) for r, t in zip(rows, [0, 0, -100])]
        got = score_positions(positions, vocab_size=2, ignore_index=-100)
        expected = math.log(2) + math.log1p(math.exp(-2.0))
        self.assertEqual((got.token_count, got.ignored_count), (2, 1))
        self.assertAlmostEqual(got.total_nll, expected, places=12)
        self.assertAlmostEqual(got.perplexity, math.exp(expected / 2), places=12)
        self.assertAlmostEqual(got.bits_per_token,
                               expected / 2 / math.log(2), places=12)

    def test_ignored_tiles_not_consumed(self):
        def exploding():
            raise AssertionError("ignored tiles must not be consumed")
            yield
        got = score_positions(
            [(exploding(), -100), ([(0, [0.0, 0.0])], 1)],
            vocab_size=2, ignore_index=-100)
        self.assertEqual(got.token_count, 1)

    def test_empty_and_all_ignored_fail(self):
        with self.assertRaises(StreamingLogprobError):
            score_positions([], vocab_size=2)
        with self.assertRaises(StreamingLogprobError):
            score_positions([([(0, [0.0])], -1)], vocab_size=1, ignore_index=-1)

    def test_merge_shards(self):
        a = CorpusScore(token_count=3, total_nll=6.0, ignored_count=1)
        b = CorpusScore(token_count=1, total_nll=0.5)
        merged = a.merge(b)
        self.assertEqual((merged.token_count, merged.ignored_count), (4, 1))
        self.assertAlmostEqual(merged.mean_nll, 6.5 / 4)
        with self.assertRaises(StreamingLogprobError):
            a.merge("nope")  # type: ignore[arg-type]

    def test_corpus_validation_and_overflow(self):
        for kwargs in (dict(token_count=-1, total_nll=0.0),
                       dict(token_count=1, total_nll=-0.1),
                       dict(token_count=0, total_nll=1.0),
                       dict(token_count=1, total_nll=float("inf"))):
            with self.assertRaises(StreamingLogprobError):
                CorpusScore(**kwargs)
        huge = CorpusScore(token_count=1, total_nll=1000.0)
        self.assertEqual(huge.perplexity, math.inf)
        with self.assertRaises(StreamingLogprobError):
            _ = CorpusScore(token_count=0, total_nll=0.0).mean_nll


if __name__ == "__main__":
    unittest.main()
