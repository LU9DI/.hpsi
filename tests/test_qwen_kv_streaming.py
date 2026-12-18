import unittest

import numpy as np

from hpsi.qwen_kv_streaming import StreamingKVWindow


def oracle(stream_k, stream_v, sink, window):
    total = stream_k.shape[0]
    idx = list(range(min(sink, total)))
    start = max(sink, total - window)
    idx += list(range(start, total))
    return stream_k[idx], stream_v[idx], np.array(idx, dtype=np.int64)


class TestStreamingKVWindow(unittest.TestCase):
    def make(self, sink=2, window=4, heads=2, dim=3):
        return StreamingKVWindow(
            kv_heads=heads, head_dim=dim, sink_tokens=sink,
            window_tokens=window, enabled=True,
        )

    def stream(self, n, heads=2, dim=3, seed=7):
        rng = np.random.default_rng(seed)
        return (rng.standard_normal((n, heads, dim), dtype=np.float32),
                rng.standard_normal((n, heads, dim), dtype=np.float32))

    def test_opt_in_required(self):
        with self.assertRaises(ValueError):
            StreamingKVWindow(kv_heads=2, head_dim=3, sink_tokens=2,
                              window_tokens=4)

    def test_invalid_geometry_rejected(self):
        for kw in (dict(kv_heads=0), dict(head_dim=0), dict(sink_tokens=-1),
                   dict(window_tokens=0), dict(kv_heads=True),
                   dict(window_tokens=1.5)):
            base = dict(kv_heads=2, head_dim=3, sink_tokens=2,
                        window_tokens=4, enabled=True)
            base.update(kw)
            with self.assertRaises(ValueError, msg=str(kw)):
                StreamingKVWindow(**base)

    def test_below_capacity_retains_all_exact(self):
        w = self.make()
        k, v = self.stream(5)
        w.append(k, v)
        mk, mv = w.materialize()
        np.testing.assert_array_equal(mk, k)
        np.testing.assert_array_equal(mv, v)
        np.testing.assert_array_equal(w.positions(), np.arange(5))
        self.assertEqual(w.stats().evicted, 0)

    def test_sink_plus_window_matches_oracle_blockwise(self):
        for sink, window, total, block in ((2, 4, 37, 5), (0, 3, 20, 1),
                                           (4, 8, 100, 16), (1, 1, 9, 3),
                                           (3, 5, 8, 8), (2, 4, 6, 2)):
            w = self.make(sink=sink, window=window)
            k, v = self.stream(total, seed=total)
            for s in range(0, total, block):
                w.append(k[s:s + block], v[s:s + block])
            ek, ev, epos = oracle(k, v, sink, window)
            mk, mv = w.materialize()
            np.testing.assert_array_equal(mk, ek)
            np.testing.assert_array_equal(mv, ev)
            np.testing.assert_array_equal(w.positions(), epos)
            self.assertLessEqual(len(w), sink + window)
            self.assertEqual(w.stats().evicted, total - len(ek))

    def test_single_token_appends_ring_wraps(self):
        w = self.make(sink=1, window=3)
        k, v = self.stream(11)
        for i in range(11):
            w.append(k[i], v[i])
        ek, ev, epos = oracle(k, v, 1, 3)
        mk, mv = w.materialize()
        np.testing.assert_array_equal(mk, ek)
        np.testing.assert_array_equal(mv, ev)
        np.testing.assert_array_equal(w.positions(), epos)
        np.testing.assert_array_equal(w.cache_positions(), np.arange(4))

    def test_oversized_first_block_keeps_sink_and_tail(self):
        w = self.make(sink=2, window=3)
        k, v = self.stream(50)
        w.append(k, v)
        ek, ev, epos = oracle(k, v, 2, 3)
        mk, mv = w.materialize()
        np.testing.assert_array_equal(mk, ek)
        np.testing.assert_array_equal(w.positions(), epos)

    def test_fail_closed_no_mutation_on_bad_append(self):
        w = self.make()
        k, v = self.stream(4)
        w.append(k, v)
        before_k, before_v = w.materialize()
        bad = [
            (k.astype(np.float64), v),
            (k[:, :1], v[:, :1]),
            (np.full_like(k, np.nan), v),
            (k, v[:2]),
            (k[0].T, v[0].T),
            (np.zeros((0, 2, 3), np.float32), np.zeros((0, 2, 3), np.float32)),
            ("nope", v),
        ]
        for bk, bv in bad:
            with self.assertRaises(ValueError):
                w.append(bk, bv)
            mk, mv = w.materialize()
            np.testing.assert_array_equal(mk, before_k)
            np.testing.assert_array_equal(mv, before_v)
            self.assertEqual(w.stats().total_seen, 4)

    def test_resident_bytes_fixed_regardless_of_stream(self):
        w = self.make(sink=4, window=1020, heads=4, dim=128)
        k, v = self.stream(64, heads=4, dim=128)
        for _ in range(50):
            w.append(k, v)
        st = w.stats()
        self.assertEqual(st.total_seen, 3200)
        self.assertEqual(st.retained, 1024)
        self.assertEqual(st.resident_bytes, 1024 * 2 * 4 * 128 * 4)
        self.assertEqual(st.unbounded_bytes, 3200 * 2 * 4 * 128 * 4)
        self.assertEqual(st.evicted, 3200 - 1024)

    def test_materialize_returns_copies(self):
        w = self.make()
        k, v = self.stream(3)
        w.append(k, v)
        mk, _ = w.materialize()
        mk[:] = 999.0
        mk2, _ = w.materialize()
        np.testing.assert_array_equal(mk2, k)

    def test_reset(self):
        w = self.make()
        k, v = self.stream(10)
        w.append(k, v)
        w.reset()
        self.assertEqual(len(w), 0)
        self.assertEqual(w.stats().total_seen, 0)
        w.append(k[:2], v[:2])
        mk, _ = w.materialize()
        np.testing.assert_array_equal(mk, k[:2])

    def test_empty_materialize_and_positions(self):
        w = self.make()
        mk, mv = w.materialize()
        self.assertEqual(mk.shape, (0, 2, 3))
        self.assertEqual(w.positions().shape, (0,))


if __name__ == "__main__":
    unittest.main()
