import unittest

from hpsi.kv_tiering import KVTieringError, TieredKVStore


def store(hot=100, cold=1000):
    return TieredKVStore(hot, cold, enabled=True)


class TestTiering(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(KVTieringError):
                TieredKVStore(100, 100, enabled=bad)

    def test_capacity_validation(self):
        for hot, cold in ((0, 100), (100, -1), (True, 100), (100, 1.5)):
            with self.assertRaises(KVTieringError):
                TieredKVStore(hot, cold, enabled=True)

    def test_put_get_exact_and_budgets(self):
        s = store(hot=30, cold=90)
        for i in range(6):
            s.put(f"k{i}", bytes([i]) * 10)
        st = s.stats()
        self.assertLessEqual(st.hot_bytes, 30)
        self.assertLessEqual(st.cold_bytes, 90)
        for i in range(6):
            self.assertEqual(s.get(f"k{i}"), bytes([i]) * 10)
        self.assertEqual(s.verify_all(), 6)

    def test_lru_eviction_order(self):
        s = store(hot=30, cold=1000)
        for k in "abc":
            s.put(k, b"x" * 10)
        s.get("a")  # a becomes MRU; b is now LRU
        s.put("d", b"x" * 10)
        self.assertEqual(s.tier_of("b"), "cold")
        self.assertEqual(s.tier_of("a"), "hot")
        self.assertEqual(s.tier_of("d"), "hot")

    def test_pinned_never_evicted_and_pressure_falls_to_cold(self):
        s = store(hot=20, cold=1000)
        s.put("sink", b"s" * 10, pin=True)
        s.put("a", b"a" * 10)
        s.put("b", b"b" * 10)  # evicts a, not sink
        self.assertEqual(s.tier_of("sink"), "hot")
        self.assertEqual(s.tier_of("a"), "cold")
        s.pin("b")
        # Hot fully pinned: new block lands in cold, nothing evicted.
        self.assertEqual(s.put("c", b"c" * 10), "cold")
        self.assertEqual(s.stats().pinned_hot_bytes, 20)

    def test_oversized_block_cold_only(self):
        s = store(hot=10, cold=100)
        self.assertEqual(s.put("big", b"B" * 50), "cold")
        with self.assertRaises(KVTieringError):
            s.get("big")  # promotion impossible
        self.assertEqual(s.get("big", promote=False), b"B" * 50)
        with self.assertRaises(KVTieringError):
            s.put("huge", b"H" * 101)  # fits neither tier
        self.assertIsNone(s.tier_of("huge"))

    def test_promotion_transactional_under_pin_pressure(self):
        s = store(hot=20, cold=1000)
        s.put("a", b"a" * 10, pin=True)
        s.put("b", b"b" * 10, pin=True)
        s.put("c", b"c" * 10)  # cold: hot fully pinned
        before = s.stats()
        with self.assertRaises(KVTieringError):
            s.get("c")
        self.assertEqual(s.stats(), before)  # zero mutation
        self.assertEqual(s.get("c", promote=False), b"c" * 10)
        s.unpin("a")
        self.assertEqual(s.get("c"), b"c" * 10)  # now promotes, evicts a
        self.assertEqual(s.tier_of("c"), "hot")
        self.assertEqual(s.tier_of("a"), "cold")

    def test_cold_capacity_fail_closed_no_partial(self):
        s = store(hot=10, cold=9)
        s.put("a", b"a" * 10)
        with self.assertRaises(KVTieringError):
            s.put("b", b"b" * 10)  # evicting a overflows cold; b doesn't fit cold either
        self.assertEqual(s.tier_of("a"), "hot")
        self.assertIsNone(s.tier_of("b"))
        self.assertEqual(s.stats().evictions, 0)

    def test_immutable_duplicate_and_bad_inputs(self):
        s = store()
        s.put("a", b"a" * 10)
        with self.assertRaises(KVTieringError):
            s.put("a", b"z" * 10)
        for key, payload in (("", b"x"), ("k", b""), ("k", bytearray(b"x")), (1, b"x")):
            with self.assertRaises(KVTieringError):
                s.put(key, payload)
        with self.assertRaises(KVTieringError):
            s.get("missing")
        with self.assertRaises(KVTieringError):
            s.delete("missing")
        with self.assertRaises(KVTieringError):
            s.put("p", b"p" * 10, pin=1)

    def test_pin_cold_rejected_delete_frees(self):
        s = store(hot=10, cold=100)
        s.put("a", b"a" * 10)
        s.put("b", b"b" * 10)  # a -> cold
        with self.assertRaises(KVTieringError):
            s.pin("a")
        s.delete("a")
        self.assertIsNone(s.tier_of("a"))
        self.assertEqual(s.stats().cold_bytes, 0)

    def test_corruption_detected_never_returned(self):
        s = store()
        s.put("a", b"a" * 10)
        s._hot["a"].payload = b"tampered!!"  # simulate tier corruption
        with self.assertRaises(KVTieringError):
            s.get("a")
        with self.assertRaises(KVTieringError):
            s.verify_all()

    def test_movement_counters(self):
        s = store(hot=20, cold=1000)
        s.put("a", b"a" * 10)
        s.put("b", b"b" * 10)
        s.put("c", b"c" * 10)  # evicts a
        s.get("a")  # promotes a, evicts b
        st = s.stats()
        self.assertEqual((st.evictions, st.bytes_evicted), (2, 20))
        self.assertEqual((st.promotions, st.bytes_promoted), (1, 10))
        self.assertEqual(st.cold_hits, 1)


    def test_ghost_admission_second_touch_promotes(self):
        s = TieredKVStore(20, 1000, ghost_capacity_entries=2, enabled=True)
        s.put("a", b"a" * 10); s.put("b", b"b" * 10); s.put("c", b"c" * 10)
        self.assertEqual(s.tier_of("a"), "cold")
        self.assertEqual(s.get("a"), b"a" * 10)  # first touch: bypass
        self.assertEqual(s.tier_of("a"), "cold")
        self.assertEqual(s.stats().admission_bypasses, 1)
        self.assertEqual(s.get("a"), b"a" * 10)  # second touch: promote
        self.assertEqual(s.tier_of("a"), "hot")
        with self.assertRaises(KVTieringError):
            TieredKVStore(20, 100, ghost_capacity_entries=-1, enabled=True)
        with self.assertRaises(KVTieringError):
            TieredKVStore(20, 100, ghost_capacity_entries=True, enabled=True)


if __name__ == "__main__":
    unittest.main()
