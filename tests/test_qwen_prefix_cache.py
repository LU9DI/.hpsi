import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.qwen_prefix_cache import PrefixCache

VOCAB = 152064  # Qwen2.5 geometry, arithmetic only


def make(max_blocks=8, block_size=4):
    bpb = PrefixCache.qwen25_7b_bytes_per_block(block_size)
    return PrefixCache(block_size=block_size, bytes_per_block=bpb,
                       max_bytes=bpb * max_blocks, vocab_size=VOCAB,
                       enabled=True)


class TestPrefixCache(unittest.TestCase):
    def test_opt_in_and_validation(self):
        with self.assertRaises(ValueError):
            PrefixCache(block_size=4, bytes_per_block=8, max_bytes=64,
                        vocab_size=VOCAB)  # enabled defaults False
        c = make()
        with self.assertRaises(ValueError):
            c.lookup([1, 2, VOCAB])       # token out of vocab
        with self.assertRaises(ValueError):
            c.lookup([1, True, 2, 3])     # bool is not a token
        with self.assertRaises(ValueError):
            c.insert([1, 2, 3, 4], [10, 11])  # id count mismatch

    def test_miss_then_exact_prefix_hit(self):
        c = make()
        prompt = list(range(10))          # 2 full blocks + partial
        self.assertEqual(c.lookup(prompt).matched_tokens, 0)
        c.insert(prompt, [100, 101])
        c.release([100, 101])
        r = c.lookup(prompt + [999])
        self.assertEqual(r.matched_tokens, 8)   # partial never cached
        self.assertEqual(r.block_ids, (100, 101))
        self.assertEqual(c.pinned_blocks, 2)
        c.release(r.block_ids)
        self.assertEqual(c.pinned_blocks, 0)

    def test_same_tokens_different_prefix_miss(self):
        c = make()
        c.insert([1, 2, 3, 4, 5, 6, 7, 8], [1, 2])
        c.release([1, 2])
        # Second block tokens identical but left context differs.
        r = c.lookup([9, 9, 9, 9, 5, 6, 7, 8])
        self.assertEqual(r.matched_tokens, 0)
        # Divergence mid-way: only the shared first block hits.
        r = c.lookup([1, 2, 3, 4, 7, 7, 7, 7])
        self.assertEqual(r.matched_tokens, 4)
        self.assertEqual(r.block_ids, (1,))
        c.release(r.block_ids)

    def test_duplicate_insert_returns_existing_id(self):
        c = make()
        c.insert([1, 2, 3, 4], [50])
        res = c.insert([1, 2, 3, 4], [51])
        self.assertEqual(res.block_ids, (50,))
        self.assertEqual(res.duplicate_ids, (51,))
        self.assertEqual(c.cached_blocks, 1)
        c.release([50, 50])               # two pins from two inserts
        with self.assertRaises(ValueError):
            c.release([50])               # double release fails closed
        with self.assertRaises(ValueError):
            c.release([12345])            # unknown id

    def test_lru_eviction_unpinned_only(self):
        c = make(max_blocks=3)
        c.insert([1] * 4, [1], pin=False)
        c.insert([2] * 4, [2], pin=False)
        c.insert([3] * 4, [3], pin=False)
        c.lookup([1] * 4)                 # touch+pin block 1 (now MRU)
        res = c.insert([4] * 4, [4], pin=False)
        self.assertEqual(res.evicted_ids, (2,))   # LRU unpinned
        self.assertEqual(c.lookup([2] * 4).matched_tokens, 0)
        self.assertEqual(c.lookup([1] * 4).matched_tokens, 4)
        c.release([1, 1])

    def test_budget_all_pinned_skips_without_evicting_live(self):
        c = make(max_blocks=2)
        c.insert([1] * 8, [1, 2])         # both pinned by inserter
        res = c.insert([9] * 4, [3])      # no room, nothing evictable
        self.assertEqual(res.skipped_blocks, 1)
        self.assertEqual(res.block_ids, ())
        self.assertEqual(c.cached_blocks, 2)   # live KV untouched
        self.assertEqual(c.evictions, 0)

    def test_partial_insert_when_budget_below_prompt(self):
        c = make(max_blocks=2)
        res = c.insert(list(range(16)), [1, 2, 3, 4], pin=False)
        self.assertEqual(res.block_ids, (1, 2))  # leading prefix fits
        self.assertEqual(res.skipped_blocks, 2)
        r = c.lookup(list(range(16)))
        self.assertEqual(r.matched_tokens, 8)    # head still reusable
        c.release(r.block_ids)

    def test_release_batch_atomicity(self):
        c = make()
        c.insert([1] * 8, [1, 2])
        with self.assertRaises(ValueError):
            c.release([1, 999])           # one bad id poisons batch
        self.assertEqual(c.pinned_blocks, 2)  # nothing released
        c.release([1, 2])

    def test_block_id_reuse_for_other_content_rejected(self):
        c = make()
        c.insert([1] * 4, [7], pin=False)
        with self.assertRaises(ValueError):
            c.insert([2] * 4, [7], pin=False)

    def test_qwen_geometry_arithmetic(self):
        # 28 layers, 4 KV heads, head_dim 128, K+V, fp16.
        self.assertEqual(PrefixCache.qwen25_7b_bytes_per_block(1),
                         28 * 4 * 128 * 2 * 2)          # 57,344 B/token
        self.assertEqual(PrefixCache.qwen25_7b_bytes_per_block(16),
                         917_504)                        # ~0.875 MiB
        c = make(max_blocks=64, block_size=16)
        self.assertEqual(c.max_blocks, 64)
        self.assertLessEqual(c.cached_bytes, 64 * 917_504)


if __name__ == "__main__":
    unittest.main()
