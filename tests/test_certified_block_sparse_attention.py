import math
import random
import unittest

from hpsi.certified_block_sparse_attention import (
    BlockMeta, BlockSparseError, build_metadata, certified_attention,
    metadata_byte_plan,
)


def exact_attention(q, all_keys, all_values):
    dim = len(q)
    scale = 1.0 / math.sqrt(dim)
    logits = [sum(a * b for a, b in zip(q, k)) * scale for k in all_keys]
    m = max(logits)
    weights = [math.exp(x - m) for x in logits]
    total = sum(weights)
    return tuple(sum(w * v[i] for w, v in zip(weights, all_values)) / total
                 for i in range(dim))


def clustered(seed=7, n_blocks=16, block_len=16, dim=16):
    rng = random.Random(seed)
    centers = [[rng.gauss(0, 3) for _ in range(dim)] for _ in range(n_blocks)]
    blocks, all_k, all_v = [], [], []
    for c in centers:
        keys = [[x + rng.gauss(0, 0.05) for x in c] for _ in range(block_len)]
        values = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(block_len)]
        all_k += keys
        all_v += values
        blocks.append((build_metadata(keys, values),
                       (lambda k=keys, v=values: (k, v))))
    query = [0.25 * x + rng.gauss(0, 0.05) for x in centers[0]]
    return query, blocks, all_k, all_v


class CertifiedBlockSparseTest(unittest.TestCase):
    def test_clustered_skips_with_certificate(self):
        q, blocks, all_k, all_v = clustered()
        res = certified_attention(q, blocks, enabled=True, epsilon=1e-3)
        exact = exact_attention(q, all_k, all_v)
        err = math.dist(res.output, exact)
        self.assertGreater(res.blocks_skipped, 0)
        self.assertLessEqual(res.omitted_mass_bound_fraction, 1e-3)
        self.assertLessEqual(err, res.output_error_certificate + 1e-12)
        self.assertEqual(res.dense_materialized, 0)
        self.assertFalse(res.exact_fallback)

    def test_skipped_blocks_never_loaded(self):
        q, blocks, _, _ = clustered()
        loaded = []
        wrapped = []
        for i, (meta, load) in enumerate(blocks):
            def make(i=i, load=load):
                def _load():
                    loaded.append(i)
                    return load()
                return _load
            wrapped.append((meta, make()))
        res = certified_attention(q, wrapped, enabled=True, epsilon=1e-3)
        self.assertEqual(len(loaded), res.blocks_computed)
        self.assertLess(len(loaded), len(blocks))

    def test_tiny_epsilon_is_exact(self):
        q, blocks, all_k, all_v = clustered()
        res = certified_attention(q, blocks, enabled=True, epsilon=1e-15)
        exact = exact_attention(q, all_k, all_v)
        self.assertLessEqual(res.omitted_mass_bound_fraction, 1e-15)
        self.assertLess(res.output_error_certificate, 1e-12)
        self.assertLess(math.dist(res.output, exact), 1e-9)

    def test_max_output_error_forces_exact_fallback(self):
        q, blocks, all_k, all_v = clustered()
        res = certified_attention(q, blocks, enabled=True, epsilon=0.05,
                                  max_output_error=1e-12)
        exact = exact_attention(q, all_k, all_v)
        self.assertTrue(res.exact_fallback)
        self.assertEqual(res.blocks_skipped, 0)
        self.assertLess(math.dist(res.output, exact), 1e-9)

    def test_metadata_bound_covers_true_max_logit(self):
        rng = random.Random(3)
        dim = 24
        for _ in range(50):
            keys = [[rng.gauss(0, 2) for _ in range(dim)] for _ in range(20)]
            values = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(20)]
            meta = build_metadata(keys, values)
            q = [rng.gauss(0, 1) for _ in range(dim)]
            scale = 1.0 / math.sqrt(dim)
            true_max = max(sum(a * b for a, b in zip(q, k)) * scale for k in keys)
            bound = (sum(a * b for a, b in zip(q, meta.centroid))
                     + math.sqrt(sum(x * x for x in q)) * meta.radius) * scale
            self.assertGreaterEqual(bound + 1e-9, true_max)

    def test_isotropic_keys_skip_little_or_nothing(self):
        # Honest negative: no cluster structure -> loose radius bound.
        rng = random.Random(11)
        dim, block_len, n_blocks = 32, 32, 16
        blocks = []
        for _ in range(n_blocks):
            keys = [[rng.gauss(0, 1) for _ in range(dim)]
                    for _ in range(block_len)]
            values = [[rng.gauss(0, 1) for _ in range(dim)]
                      for _ in range(block_len)]
            blocks.append((build_metadata(keys, values),
                           (lambda k=keys, v=values: (k, v))))
        q = [rng.gauss(0, 1) for _ in range(dim)]
        res = certified_attention(q, blocks, enabled=True, epsilon=1e-3)
        self.assertLessEqual(res.blocks_skipped, 2)

    def test_single_block_exact(self):
        q, blocks, all_k, all_v = clustered(n_blocks=1)
        res = certified_attention(q, blocks, enabled=True, epsilon=0.5)
        self.assertEqual(res.blocks_computed, 1)
        self.assertLess(math.dist(res.output,
                                  exact_attention(q, all_k, all_v)), 1e-9)

    def test_byte_plan(self):
        plan = metadata_byte_plan(dim=128, block_len=64)
        self.assertEqual(plan["metadata_bytes"], 260)
        self.assertEqual(plan["kv_bytes"], 32768)
        self.assertLess(plan["metadata_fraction_of_kv"], 0.01)

    def test_fail_closed(self):
        q, blocks, _, _ = clustered(n_blocks=2)
        with self.assertRaises(BlockSparseError):
            certified_attention(q, blocks)  # not opted in
        with self.assertRaises(BlockSparseError):
            certified_attention(q, blocks, enabled=1)  # strict True only
        for eps in (0.0, 1.0, -0.1, float("nan"), True):
            with self.assertRaises(BlockSparseError):
                certified_attention(q, blocks, enabled=True, epsilon=eps)
        with self.assertRaises(BlockSparseError):
            certified_attention(q, [], enabled=True)
        with self.assertRaises(BlockSparseError):
            certified_attention([float("inf")] * len(q), blocks, enabled=True)
        bad_meta = BlockMeta(centroid=tuple(q), radius=-1.0,
                             max_value_norm=1.0, length=16)
        with self.assertRaises(BlockSparseError):
            certified_attention(q, [(bad_meta, blocks[0][1])], enabled=True)
        meta, _ = blocks[0]
        with self.assertRaises(BlockSparseError):  # loader length mismatch
            certified_attention(q, [(meta, lambda: ([q], [q]))], enabled=True)
        with self.assertRaises(BlockSparseError):
            build_metadata([], [])
        with self.assertRaises(BlockSparseError):
            metadata_byte_plan(dim=0, block_len=64)


if __name__ == "__main__":
    unittest.main()
