import math
import random
import unittest

from hpsi.exact_topk_prune import (ExactTopkError, ExactTopkPruner,
                                   TileMeta, build_tile_meta,
                                   exact_topk_memory_plan)


def make(vocab=512, dim=16, tile=64, seed=7, clustered=False):
    rng = random.Random(seed)
    rows = []
    for i in range(vocab):
        if clustered and i >= tile:
            # far tiles: centroid strongly negative along h=e0-ish
            rows.append([-5.0 + rng.uniform(-0.01, 0.01)]
                        + [rng.uniform(-0.01, 0.01)] * (dim - 1))
        elif clustered:
            rows.append([rng.uniform(0, 1)] + [rng.uniform(-0.1, 0.1)]
                        * (dim - 1))
        else:
            rows.append([rng.gauss(0, 1) for _ in range(dim)])
    tiles = [build_tile_meta(s, rows[s:s + tile])
             for s in range(0, vocab, tile)]
    pruner = ExactTopkPruner(vocab, dim, tiles, enabled=True)
    calls = []

    def provider(idx):
        calls.append(idx)
        t = tiles[idx]
        return rows[t.start:t.start + t.count]

    return rows, tiles, pruner, provider, calls


def oracle(rows, h, k):
    logits = [(i, math.fsum(a * b for a, b in zip(h, r)))
              for i, r in enumerate(rows)]
    return tuple(sorted(logits, key=lambda p: (-p[1], p[0]))[:k])


class ExactTopkTest(unittest.TestCase):
    def test_random_matches_dense_oracle(self):
        rows, _, p, prov, _ = make()
        rng = random.Random(1)
        for k in (1, 5, 40):
            h = [rng.gauss(0, 1) for _ in range(16)]
            got = p.topk(h, k, prov)
            self.assertEqual([t for t, _ in got.topk],
                             [t for t, _ in oracle(rows, h, k)])
            for (_, a), (_, b) in zip(got.topk, oracle(rows, h, k)):
                self.assertAlmostEqual(a, b, places=12)
            self.assertEqual(got.dense_materialized, 0)

    def test_clustered_skips_most_tiles_provider_not_called(self):
        rows, tiles, p, prov, calls = make(clustered=True)
        h = [1.0] + [0.0] * 15
        got = p.topk(h, 5, prov)
        self.assertEqual(got.topk, oracle(rows, h, 5))
        self.assertEqual(len(got.fetched_tiles), 1)
        self.assertEqual(calls, list(got.fetched_tiles))
        self.assertEqual(len(got.skipped_tiles), len(tiles) - 1)

    def test_exact_ties_smallest_ids_win(self):
        rows = [[1.0, 0.0]] * 8
        tiles = [build_tile_meta(0, rows[:4]), build_tile_meta(4, rows[4:])]
        p = ExactTopkPruner(8, 2, tiles, enabled=True)
        got = p.topk([1.0, 0.0], 3, lambda i: rows[i * 4:(i + 1) * 4])
        self.assertEqual([t for t, _ in got.topk], [0, 1, 2])

    def test_zero_hidden_fetches_nothing(self):
        _, tiles, p, prov, calls = make()
        got = p.topk([0.0] * 16, 4, prov)
        self.assertEqual(got.topk, tuple((i, 0.0) for i in range(4)))
        self.assertEqual(calls, [])
        self.assertEqual(len(got.skipped_tiles), len(tiles))

    def test_k_equals_vocab_fetches_all(self):
        rows, tiles, p, prov, _ = make(vocab=128, tile=64)
        h = [0.1] * 16
        got = p.topk(h, 128, prov)
        self.assertEqual(len(got.fetched_tiles), len(tiles))
        self.assertEqual([t for t, _ in got.topk],
                         [t for t, _ in oracle(rows, h, 128)])

    def test_partial_last_tile(self):
        rows, tiles, p, prov, _ = make(vocab=100, tile=64)
        h = [1.0] + [0.0] * 15
        got = p.topk(h, 3, prov)
        self.assertEqual(got.topk, oracle(rows, h, 3))

    def test_no_opt_in_fails_closed(self):
        _, tiles, _, _, _ = make()
        with self.assertRaises(ExactTopkError):
            ExactTopkPruner(512, 16, tiles)
        with self.assertRaises(ExactTopkError):
            ExactTopkPruner(512, 16, tiles, enabled=1)

    def test_bad_coverage_fails_closed(self):
        t = build_tile_meta(0, [[1.0, 0.0]])
        with self.assertRaises(ExactTopkError):  # gap
            ExactTopkPruner(2, 2, [t, TileMeta(5, 1, (0.0, 0.0), 0.0)],
                            enabled=True)
        with self.assertRaises(ExactTopkError):  # short coverage
            ExactTopkPruner(2, 2, [t], enabled=True)
        with self.assertRaises(ExactTopkError):  # negative radius
            ExactTopkPruner(1, 2, [TileMeta(0, 1, (0.0, 0.0), -1.0)],
                            enabled=True)
        with self.assertRaises(ExactTopkError):  # NaN centroid
            ExactTopkPruner(1, 2,
                            [TileMeta(0, 1, (float("nan"), 0.0), 0.0)],
                            enabled=True)

    def test_bad_inputs_fail_closed(self):
        _, _, p, prov, _ = make()
        for bad_k in (0, 513, True, 1.5):
            with self.assertRaises(ExactTopkError):
                p.topk([0.0] * 16, bad_k, prov)
        for bad_h in ([float("nan")] * 16, [True] * 16, ["x"] * 16,
                      [0.0] * 15):
            with self.assertRaises(ExactTopkError):
                p.topk(bad_h, 1, prov)
        with self.assertRaises(ExactTopkError):
            p.topk([0.0] * 16, 1, provider=None)

    def test_provider_shape_errors_fail_closed(self):
        _, _, p, _, _ = make(vocab=128, tile=64)
        h = [1.0] + [0.0] * 15
        with self.assertRaises(ExactTopkError):  # wrong row count
            p.topk(h, 1, lambda i: [[0.0] * 16])
        with self.assertRaises(ExactTopkError):  # wrong dim
            p.topk(h, 1, lambda i: [[0.0] * 3] * 64)
        with self.assertRaises(ExactTopkError):  # NaN row
            p.topk(h, 1, lambda i: [[float("inf")] * 16] * 64)

    def test_lying_metadata_on_fetched_tile_detected(self):
        # centroid/radius claim bound 0 but row logit is 10.
        tile = TileMeta(0, 1, (0.0, 0.0), 0.0)
        p = ExactTopkPruner(1, 2, [tile], enabled=True)
        with self.assertRaises(ExactTopkError):
            p.topk([1.0, 0.0], 1, lambda i: [[10.0, 0.0]])

    def test_build_tile_meta_radius_certifies_rows(self):
        rng = random.Random(3)
        rows = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(50)]
        meta = build_tile_meta(10, rows)
        self.assertEqual((meta.start, meta.count), (10, 50))
        for r in rows:
            d = math.sqrt(sum((a - b) ** 2
                              for a, b in zip(r, meta.centroid)))
            self.assertLessEqual(d, meta.radius + 1e-12)
        with self.assertRaises(ExactTopkError):
            build_tile_meta(0, [])
        with self.assertRaises(ExactTopkError):
            build_tile_meta(-1, [[1.0]])

    def test_stats_and_memory_plan(self):
        _, _, p, prov, _ = make(clustered=True)
        p.topk([1.0] + [0.0] * 15, 5, prov)
        self.assertEqual(p.stats["calls"], 1)
        self.assertEqual(p.stats["fetched_tiles"], 1)
        self.assertEqual(p.stats["fetched_rows"], 64)
        plan = exact_topk_memory_plan(151936, 3584, 1024)
        self.assertEqual(plan["n_tiles"], 149)
        self.assertEqual(plan["dense_fetch_bytes_per_token"],
                         151936 * 3584 * 2)
        self.assertEqual(plan["one_tile_fetch_bytes"], 1024 * 3584 * 2)
        self.assertEqual(plan["dense_logits_materialized_bytes"], 0)
        with self.assertRaises(ExactTopkError):
            exact_topk_memory_plan(0, 3584, 1024)


if __name__ == "__main__":
    unittest.main()
