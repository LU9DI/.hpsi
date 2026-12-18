import math
import random
import unittest

from hpsi.split_kv import (
    PartialAttention,
    SplitKVDecoder,
    SplitKVError,
    merge_partials,
    partial_attention,
    partial_state_bytes,
    split_ranges,
)


def dense_oracle(q, keys, values, scale=None):
    s = scale or 1.0 / math.sqrt(len(q))
    scores = [s * sum(a * b for a, b in zip(q, k)) for k in keys]
    m = max(scores)
    w = [math.exp(x - m) for x in scores]
    tot = sum(w)
    return tuple(sum(wi * v[i] for wi, v in zip(w, values)) / tot for i in range(len(q)))


def make(rng, n, d):
    q = [rng.gauss(0, 1) for _ in range(d)]
    keys = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    vals = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    return q, keys, vals


class TestSplitKV(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(49)

    def test_opt_in_strict(self):
        q, k, v = make(self.rng, 4, 8)
        for bad in (False, 1, "yes", None):
            with self.assertRaises(SplitKVError):
                partial_attention(q, k, v, enabled=bad)
            with self.assertRaises(SplitKVError):
                SplitKVDecoder(enabled=bad)
            with self.assertRaises(SplitKVError):
                merge_partials([], enabled=bad)

    def test_exact_vs_dense_many_splits(self):
        q, k, v = make(self.rng, 257, 32)
        want = dense_oracle(q, k, v)
        for splits in (1, 2, 3, 8, 64, 257, 512):  # incl. empty splits
            parts = [partial_attention(q, k[a:b], v[a:b], enabled=True)
                     for a, b in split_ranges(257, splits)]
            got = merge_partials(parts, enabled=True).finalize()
            self.assertLessEqual(max(abs(a - b) for a, b in zip(got, want)), 1e-12)

    def test_merge_order_invariant_and_associative(self):
        q, k, v = make(self.rng, 90, 16)
        parts = [partial_attention(q, k[a:b], v[a:b], enabled=True)
                 for a, b in split_ranges(90, 9)]
        shuffled = parts[:]
        self.rng.shuffle(shuffled)
        a = merge_partials(parts, enabled=True).finalize()
        b = merge_partials(shuffled, enabled=True).finalize()
        c = merge_partials([merge_partials(parts[:4], enabled=True),
                            merge_partials(parts[4:], enabled=True)],
                           enabled=True).finalize()
        for x, y in ((a, b), (a, c)):
            self.assertLessEqual(max(abs(i - j) for i, j in zip(x, y)), 1e-12)

    def test_empty_shard_is_identity(self):
        q, k, v = make(self.rng, 10, 8)
        empty = partial_attention(q, [], [], enabled=True)
        self.assertEqual(empty.count, 0)
        merged = merge_partials([empty, partial_attention(q, k, v, enabled=True)],
                                enabled=True)
        self.assertEqual(merged.count, 10)
        with self.assertRaises(SplitKVError):
            empty.finalize()
        with self.assertRaises(SplitKVError):
            merge_partials([empty], enabled=True).finalize()

    def test_extreme_scores_no_overflow(self):
        # One shard dominates by ~800 nats; exp of the loser underflows to 0.
        q = [100.0, 0.0]
        k = [[100.0, 0.0], [-100.0, 0.0]]
        v = [[1.0, 2.0], [9.0, 9.0]]
        parts = [partial_attention(q, k[i:i + 1], v[i:i + 1], enabled=True, scale=1.0)
                 for i in range(2)]
        got = merge_partials(parts, enabled=True).finalize()
        self.assertAlmostEqual(got[0], 1.0, places=12)
        self.assertAlmostEqual(got[1], 2.0, places=12)

    def test_decoder_streaming_gqa(self):
        rng = self.rng
        d, group, kv_heads, n = 16, 4, 2, 130
        queries = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(group * kv_heads)]
        keys = [[[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
                for _ in range(kv_heads)]
        vals = [[[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
                for _ in range(kv_heads)]
        shards = [([keys[h][a:b] for h in range(kv_heads)],
                   [vals[h][a:b] for h in range(kv_heads)])
                  for a, b in split_ranges(n, 7)]
        rng.shuffle(shards)  # out-of-order arrival; merge is order-invariant
        dec = SplitKVDecoder(enabled=True)
        got = dec.decode_heads(queries, shards, group_size=group)
        for h, q in enumerate(queries):
            want = dense_oracle(q, keys[h // group], vals[h // group])
            self.assertLessEqual(max(abs(a - b) for a, b in zip(got[h], want)), 1e-12)
        self.assertEqual(dec.stats["tokens"], n)
        self.assertEqual(dec.stats["dense_scores_materialized"], 0)
        self.assertEqual(dec.stats["partial_state_bytes"],
                         partial_state_bytes(len(queries), d))

    def test_entry_roundtrip_and_corruption(self):
        q, k, v = make(self.rng, 5, 8)
        p = partial_attention(q, k, v, enabled=True)
        self.assertEqual(PartialAttention.from_entry(p.to_entry()), p)
        e = partial_attention(q, [], [], enabled=True)
        self.assertEqual(PartialAttention.from_entry(e.to_entry()), e)
        for bad in ({"m": 0.0, "l": 0.0, "acc": [0.0] * 8, "count": 3},
                    {"m": None, "l": 1.0, "acc": [0.0] * 8, "count": 0},
                    {"m": 0.0, "l": -1.0, "acc": [0.0] * 8, "count": 1},
                    {"m": 0.0, "l": 1.0, "acc": [0.0] * 8},
                    {"m": float("nan"), "l": 1.0, "acc": [0.0] * 8, "count": 1}):
            with self.assertRaises(SplitKVError):
                PartialAttention.from_entry(bad)

    def test_fail_closed_inputs(self):
        q, k, v = make(self.rng, 4, 8)
        cases = [
            lambda: partial_attention(q, k, v[:-1], enabled=True),
            lambda: partial_attention(q, [[0.0] * 7] * 4, v, enabled=True),
            lambda: partial_attention([float("nan")] * 8, k, v, enabled=True),
            lambda: partial_attention([True] * 8, k, v, enabled=True),
            lambda: partial_attention(q, k, v, enabled=True, scale=0.0),
            lambda: partial_attention(q, k, v, enabled=True, scale=-1.0),
            lambda: merge_partials([], enabled=True),
            lambda: merge_partials([object()], enabled=True),
            lambda: split_ranges(10, 0),
            lambda: split_ranges(-1, 2),
            lambda: SplitKVDecoder(enabled=True).decode(q, []),
            lambda: SplitKVDecoder(enabled=True).decode(q, [([], [])]),
            lambda: SplitKVDecoder(enabled=True).decode_heads([q, q], [], group_size=3),
        ]
        for fn in cases:
            with self.assertRaises(SplitKVError):
                fn()

    def test_split_ranges_balanced(self):
        for n, s in ((0, 3), (5, 5), (10, 3), (257, 64)):
            r = split_ranges(n, s)
            self.assertEqual(len(r), s)
            self.assertEqual([i for a, b in r for i in range(a, b)], list(range(n)))
            sizes = [b - a for a, b in r]
            self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_state_bytes_formula(self):
        self.assertEqual(partial_state_bytes(28, 128), 28 * 130 * 8)
        with self.assertRaises(SplitKVError):
            partial_state_bytes(0, 128)


if __name__ == "__main__":
    unittest.main()
