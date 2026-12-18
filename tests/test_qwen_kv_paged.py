"""Tests for opt-in paged KV cache (synthetic data only)."""

import unittest

import numpy as np

from hpsi.qwen_kv_paged import (
    PagedKVExhausted,
    PagedKVPool,
)


def make_pool(num_blocks=16, block_size=4, layers=2, kv_heads=2,
              head_dim=3, dtype=np.float32):
    return PagedKVPool(num_blocks=num_blocks, block_size=block_size,
                       layers=layers, kv_heads=kv_heads,
                       head_dim=head_dim, dtype=dtype)


def tokens(pool, n, seed=0):
    rng = np.random.default_rng(seed)
    shape = (n, pool.layers, pool.kv_heads, pool.head_dim)
    ks = rng.standard_normal(shape).astype(pool.dtype)
    vs = rng.standard_normal(shape).astype(pool.dtype)
    return ks, vs


class TestPagedKV(unittest.TestCase):
    def test_gather_matches_contiguous_reference(self):
        pool = make_pool()
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 11)  # crosses 3 blocks of 4
        seq.append_many(ks, vs)
        self.assertEqual(seq.length, 11)
        self.assertEqual(len(seq.block_table), 3)
        self.assertEqual(seq.wasted_slots, 1)
        for layer in range(pool.layers):
            k, v = seq.gather(layer)
            np.testing.assert_array_equal(
                k, np.transpose(ks[:, layer], (1, 0, 2)))
            np.testing.assert_array_equal(
                v, np.transpose(vs[:, layer], (1, 0, 2)))

    def test_append_one_by_one_equals_append_many(self):
        pool = make_pool()
        a, b = pool.new_sequence(), pool.new_sequence()
        ks, vs = tokens(pool, 9, seed=1)
        a.append_many(ks, vs)
        for i in range(9):
            b.append(ks[i], vs[i])
        for layer in range(pool.layers):
            np.testing.assert_array_equal(a.gather(layer)[0],
                                          b.gather(layer)[0])

    def test_fork_shares_then_copy_on_write_diverges(self):
        pool = make_pool()
        parent = pool.new_sequence()
        ks, vs = tokens(pool, 6, seed=2)  # 1 full + 1 partial block
        parent.append_many(ks, vs)
        used_before = pool.used_blocks
        child = parent.fork()
        self.assertEqual(pool.used_blocks, used_before)  # no alloc
        self.assertEqual(pool.shared_blocks, 2)
        # Divergent append copies only the partial tail block.
        ck, cv = tokens(pool, 1, seed=3)
        child.append(ck[0], cv[0])
        self.assertEqual(pool.used_blocks, used_before + 1)
        self.assertEqual(pool.shared_blocks, 1)  # full block still shared
        # Parent untouched, exact.
        self.assertEqual(parent.length, 6)
        k, _ = parent.gather(0)
        np.testing.assert_array_equal(
            k, np.transpose(ks[:, 0], (1, 0, 2)))
        # Child = prefix + its own token.
        k, _ = child.gather(0)
        expect = np.concatenate(
            [np.transpose(ks[:, 0], (1, 0, 2)),
             np.transpose(ck[:, 0], (1, 0, 2))], axis=1)
        np.testing.assert_array_equal(k, expect)

    def test_fork_at_block_boundary_needs_no_copy(self):
        pool = make_pool()
        parent = pool.new_sequence()
        ks, vs = tokens(pool, 8, seed=4)  # exactly 2 full blocks
        parent.append_many(ks, vs)
        child = parent.fork()
        ck, cv = tokens(pool, 1, seed=5)
        child.append(ck[0], cv[0])  # fresh block, no CoW copy
        self.assertEqual(pool.used_blocks, 3)
        self.assertEqual(pool.shared_blocks, 2)
        self.assertEqual(parent.length, 8)

    def test_exhaustion_is_atomic(self):
        pool = make_pool(num_blocks=2, block_size=4)
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 8, seed=6)
        seq.append_many(ks, vs)
        self.assertEqual(pool.free_blocks, 0)
        extra_k, extra_v = tokens(pool, 1, seed=7)
        with self.assertRaises(PagedKVExhausted):
            seq.append(extra_k[0], extra_v[0])
        self.assertEqual(seq.length, 8)
        # append_many pre-check: nothing written on failure.
        pool2 = make_pool(num_blocks=3, block_size=4)
        seq2 = pool2.new_sequence()
        big_k, big_v = tokens(pool2, 13, seed=8)  # needs 4 blocks
        with self.assertRaises(PagedKVExhausted):
            seq2.append_many(big_k, big_v)
        self.assertEqual(seq2.length, 0)
        self.assertEqual(pool2.used_blocks, 0)

    def test_cow_exhaustion_leaves_refcounts_untouched(self):
        pool = make_pool(num_blocks=2, block_size=4)
        parent = pool.new_sequence()
        ks, vs = tokens(pool, 6, seed=9)
        parent.append_many(ks, vs)  # uses both blocks
        child = parent.fork()
        ck, cv = tokens(pool, 1, seed=10)
        with self.assertRaises(PagedKVExhausted):
            child.append(ck[0], cv[0])  # CoW needs a 3rd block
        self.assertEqual(child.length, 6)
        self.assertEqual(pool.shared_blocks, 2)
        child.release()
        self.assertEqual(pool.used_blocks, 2)  # parent still holds
        parent.release()
        self.assertEqual(pool.used_blocks, 0)

    def test_release_returns_blocks_for_reuse(self):
        pool = make_pool(num_blocks=2, block_size=4)
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 8, seed=11)
        seq.append_many(ks, vs)
        seq.release()
        self.assertEqual(pool.free_blocks, 2)
        seq2 = pool.new_sequence()
        seq2.append_many(ks, vs)  # fits again
        self.assertEqual(seq2.length, 8)

    def test_use_after_release_and_double_release_raise(self):
        pool = make_pool()
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 1, seed=12)
        seq.append(ks[0], vs[0])
        seq.release()
        with self.assertRaises(RuntimeError):
            seq.release()
        with self.assertRaises(RuntimeError):
            seq.append(ks[0], vs[0])
        with self.assertRaises(RuntimeError):
            seq.fork()
        with self.assertRaises(RuntimeError):
            seq.gather(0)

    def test_validation_fail_closed(self):
        with self.assertRaises(ValueError):
            make_pool(num_blocks=0)
        with self.assertRaises(TypeError):
            make_pool(block_size=True)
        with self.assertRaises(TypeError):
            make_pool(dtype=np.float64)
        pool = make_pool()
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 1, seed=13)
        with self.assertRaises(ValueError):
            seq.append(ks[0][:, :, :-1], vs[0])  # wrong head_dim
        with self.assertRaises(TypeError):
            seq.append(ks[0].astype(np.float16), vs[0])  # wrong dtype
        bad = ks[0].copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            seq.append(bad, vs[0])
        self.assertEqual(seq.length, 0)
        self.assertEqual(pool.used_blocks, 0)
        with self.assertRaises(ValueError):
            seq.gather(pool.layers)

    def test_empty_sequence_and_zero_append(self):
        pool = make_pool()
        seq = pool.new_sequence()
        ks, vs = tokens(pool, 0, seed=14)
        seq.append_many(ks, vs)
        k, v = seq.gather(0)
        self.assertEqual(k.shape, (pool.kv_heads, 0, pool.head_dim))
        self.assertEqual(seq.wasted_slots, 0)

    def test_many_forks_share_prefix_bytes(self):
        # Synthetic arithmetic: 4 samples over a 64-token prefix,
        # block_size 16 -> shared prefix stored once.
        pool = make_pool(num_blocks=64, block_size=16, layers=2,
                         kv_heads=2, head_dim=3)
        parent = pool.new_sequence()
        ks, vs = tokens(pool, 64, seed=15)
        parent.append_many(ks, vs)
        children = [parent.fork() for _ in range(4)]
        self.assertEqual(pool.used_blocks, 4)
        for i, child in enumerate(children):
            ck, cv = tokens(pool, 1, seed=100 + i)
            child.append(ck[0], cv[0])  # boundary: 1 fresh block each
        self.assertEqual(pool.used_blocks, 8)
        # Contiguous copies would hold 4 * 65 tokens of blocks
        # (5 blocks each at block_size 16) = 20 blocks.
        self.assertLess(pool.used_blocks, 20)
        stats = pool.stats()
        self.assertEqual(stats["shared_blocks"], 4)
        self.assertEqual(stats["used_bytes"],
                         8 * stats["block_bytes"])


if __name__ == "__main__":
    unittest.main()
