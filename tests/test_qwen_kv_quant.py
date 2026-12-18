import unittest

import numpy as np

from hpsi.qwen_adapter import QwenConfig
from hpsi.qwen_kv_quant import QuantizedGQAKVCache, quantized_kv_bytes

TOY = QwenConfig(hidden_size=64, intermediate_size=128,
                 num_hidden_layers=3, num_attention_heads=8,
                 num_key_value_heads=2, vocab_size=512)


def synth(seq, seed=7, scale=1.0):
    rng = np.random.default_rng(seed)
    k = (rng.standard_normal((seq, 2, 8)) * scale).astype(np.float32)
    v = (rng.standard_normal((seq, 2, 8)) * scale).astype(np.float32)
    return k, v


class TestQuantizedKV(unittest.TestCase):
    def test_error_bounded_by_half_scale(self):
        cache = QuantizedGQAKVCache(TOY, 64)
        k, v = synth(40)
        cache.append_block(k, v)
        ks, vs = cache.scales_block(0, 40)
        kerr = np.abs(cache.keys_block(0, 40) - k.transpose(1, 0, 2))
        verr = np.abs(cache.values_block(0, 40) - v.transpose(1, 0, 2))
        self.assertTrue(np.all(kerr <= ks[:, :, None] / 2 * (1 + 1e-5) + 1e-12))
        self.assertTrue(np.all(verr <= vs[:, :, None] / 2 * (1 + 1e-5) + 1e-12))

    def test_zero_block_exact(self):
        cache = QuantizedGQAKVCache(TOY, 8)
        z = np.zeros((3, 2, 8), dtype=np.float32)
        cache.append_block(z, z)
        self.assertTrue(np.all(cache.keys_block(0, 3) == 0))

    def test_chunked_reads_equal_whole(self):
        cache = QuantizedGQAKVCache(TOY, 64, max_block_positions=16)
        k, v = synth(40)
        cache.append_block(k, v)
        parts = [cache.keys_block(s, min(s + 16, 40))
                 for s in range(0, 40, 16)]
        whole = QuantizedGQAKVCache(TOY, 64)
        whole.append_block(k, v)
        np.testing.assert_array_equal(
            np.concatenate(parts, axis=1), whole.keys_block(0, 40))

    def test_dense_read_refused(self):
        cache = QuantizedGQAKVCache(TOY, 64, max_block_positions=8)
        k, v = synth(20)
        cache.append_block(k, v)
        with self.assertRaises(ValueError):
            cache.keys_block(0, 20)

    def test_fail_closed_no_mutation(self):
        cache = QuantizedGQAKVCache(TOY, 16)
        k, v = synth(4)
        cache.append_block(k, v)
        before = cache.keys_block(0, 4).copy()
        bad = k.copy(); bad[0, 0, 0] = np.nan
        for args in [(bad, v), (k.astype(np.float64), v),
                     (k, v[:2]), (np.zeros((0, 2, 8), np.float32),) * 2]:
            with self.assertRaises(ValueError):
                cache.append_block(*args)
        k2, v2 = synth(13, seed=9)
        with self.assertRaises(ValueError):  # overflow 4+13 > 16
            cache.append_block(k2, v2)
        self.assertEqual(cache.length, 4)
        np.testing.assert_array_equal(cache.keys_block(0, 4), before)

    def test_invalid_spans(self):
        cache = QuantizedGQAKVCache(TOY, 16)
        k, v = synth(4)
        cache.append_block(k, v)
        for span in [(-1, 2), (2, 2), (0, 5), (True, 2), (0, 2.0)]:
            with self.assertRaises(ValueError):
                cache.keys_block(*span)

    def test_real_geometry_bytes(self):
        cfg = QwenConfig()
        per_token_all_layers = quantized_kv_bytes(cfg, 1, layers=28)
        self.assertEqual(per_token_all_layers, 28 * 2 * 4 * 132)
        self.assertEqual(quantized_kv_bytes(cfg, 131072, layers=28),
                         29568 * 131072)
        cache = QuantizedGQAKVCache(cfg, 128)
        k = np.ones((128, 4, 128), dtype=np.float32)
        cache.append_block(k, k)
        st = cache.stats()
        self.assertEqual(st.used_bytes, 2 * 4 * 128 * 132)
        self.assertAlmostEqual(st.saving_x, 512 / 132, places=6)
        self.assertEqual(st.dense_kv_bytes_materialized, 0)
        self.assertEqual(st.downloaded_bytes, 0)

    def test_relative_error_small_on_gaussian(self):
        cache = QuantizedGQAKVCache(TOY, 256)
        k, v = synth(256, seed=11)
        cache.append_block(k, v)
        rec = cache.keys_block(0, 256)
        rel = np.linalg.norm(rec - k.transpose(1, 0, 2)) \
            / np.linalg.norm(k)
        self.assertLess(rel, 0.01)  # synthetic only, no quality claim


if __name__ == "__main__":
    unittest.main()
