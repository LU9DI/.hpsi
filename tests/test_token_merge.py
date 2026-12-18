"""Tests for hpsi_token_merge (stdlib unittest, synthetic only)."""

import math
import random
import unittest

from hpsi.token_merge import TokenMergeError, TokenMerger


def clustered(n=256, dim=32, clusters=16, noise=0.01, seed=7):
    rng = random.Random(seed)
    bases = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(clusters)]
    out = []
    for _ in range(n):
        base = bases[rng.randrange(clusters)]  # one cluster per token
        out.append([base[d] + rng.gauss(0, noise) for d in range(dim)])
    return out


class TestTokenMerge(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(TokenMergeError):
                TokenMerger(enabled=bad)

    def test_config_bounds(self):
        for kw in (
            {"max_merge_ratio": 0},
            {"max_merge_ratio": 0.51},
            {"max_merge_ratio": float("nan")},
            {"min_cosine": 1.01},
            {"min_cosine": -1.01},
            {"min_cosine": True},
        ):
            with self.assertRaises(TokenMergeError):
                TokenMerger(enabled=True, **kw)

    def test_clustered_merges_and_mass_preserved(self):
        toks = clustered()
        r = TokenMerger(enabled=True, max_merge_ratio=0.25, min_cosine=0.95).merge(toks)
        self.assertEqual(r.merges, 64)  # ratio cap binds: 25% of 256
        self.assertEqual(r.tokens_out, 192)
        self.assertAlmostEqual(sum(r.sizes), 256.0)
        flat = sorted(i for g in r.groups for i in g)
        self.assertEqual(flat, list(range(256)))  # partition, no loss/dup
        self.assertGreaterEqual(r.min_merged_cosine, 0.95)

    def test_dissimilar_is_noop(self):
        rng = random.Random(3)
        toks = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(128)]
        r = TokenMerger(enabled=True, min_cosine=0.95).merge(toks)
        self.assertEqual(r.merges, 0)
        self.assertEqual(r.tokens_out, 128)
        self.assertIsNone(r.min_merged_cosine)
        for got, want in zip(r.tokens, toks):
            self.assertEqual(got, tuple(want))

    def test_merged_value_is_mass_weighted(self):
        toks = [[2.0, 0.0], [4.0, 0.0], [0.0, 3.0], [0.0, 5.0]]
        r = TokenMerger(enabled=True, max_merge_ratio=0.5, min_cosine=0.99).merge(
            toks, sizes=[1.0, 3.0, 1.0, 1.0]
        )
        self.assertEqual(r.merges, 2)
        by_group = {g: t for g, t in zip(r.groups, r.tokens)}
        self.assertEqual(by_group[(0, 1)], ((2.0 + 12.0) / 4.0, 0.0))
        self.assertEqual(by_group[(2, 3)], (0.0, 4.0))
        self.assertAlmostEqual(sum(r.sizes), 6.0)

    def test_protected_never_merged(self):
        toks = clustered(n=64)
        r = TokenMerger(enabled=True, max_merge_ratio=0.5, min_cosine=0.9).merge(
            toks, protected={0, 1, 2, 3}
        )
        for g in r.groups:
            if any(i < 4 for i in g):
                self.assertEqual(len(g), 1)

    def test_each_b_used_once_and_deterministic(self):
        toks = clustered(n=128, clusters=4)
        m = TokenMerger(enabled=True, max_merge_ratio=0.5, min_cosine=0.9)
        r1, r2 = m.merge(toks), m.merge(toks)
        self.assertEqual(r1, r2)
        self.assertTrue(all(len(g) <= 2 for g in r1.groups))

    def test_log_size_bias(self):
        toks = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        r = TokenMerger(enabled=True, max_merge_ratio=0.5, min_cosine=0.99).merge(toks)
        for size, bias in zip(r.sizes, r.log_size_bias):
            self.assertAlmostEqual(bias, math.log(size))

    def test_unmerge_shape_and_values(self):
        toks = clustered(n=64)
        r = TokenMerger(enabled=True, min_cosine=0.9).merge(toks)
        back = r.unmerge()
        self.assertEqual(len(back), 64)
        for tok, group in zip(r.tokens, r.groups):
            for i in group:
                self.assertEqual(back[i], tok)

    def test_period2_alternation_defeats_bipartite_split(self):
        # Known limitation, pinned: identical tokens all land in the
        # same alternating set, so one round merges nothing.
        a, b = [1.0, 0.0], [0.0, 1.0]
        toks = [a, b] * 16
        r = TokenMerger(enabled=True, max_merge_ratio=0.5, min_cosine=0.99).merge(toks)
        self.assertEqual(r.merges, 0)

    def test_single_token_noop(self):
        r = TokenMerger(enabled=True).merge([[1.0, 2.0]])
        self.assertEqual((r.merges, r.tokens_out), (0, 1))

    def test_invalid_tokens_fail_closed(self):
        m = TokenMerger(enabled=True)
        for bad in (
            [],
            [[]],
            [[1.0], [1.0, 2.0]],
            [[float("nan"), 1.0], [1.0, 1.0]],
            [[float("inf"), 1.0], [1.0, 1.0]],
            [[True, 1.0], [1.0, 1.0]],
            [["x", 1.0], [1.0, 1.0]],
            [[0.0, 0.0], [1.0, 1.0]],  # zero norm
            "nope",
        ):
            with self.assertRaises(TokenMergeError):
                m.merge(bad)

    def test_invalid_sizes_and_protected(self):
        m = TokenMerger(enabled=True)
        toks = [[1.0, 0.0], [0.0, 1.0]]
        for kw in (
            {"sizes": [1.0]},
            {"sizes": [1.0, 0.0]},
            {"sizes": [1.0, -1.0]},
            {"sizes": [1.0, float("nan")]},
            {"protected": {2}},
            {"protected": {-1}},
            {"protected": {True}},
            {"protected": "0"},
        ):
            with self.assertRaises(TokenMergeError):
                m.merge(toks, **kw)


if __name__ == "__main__":
    unittest.main()
