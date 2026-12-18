import random
import struct
import unittest

from hpsi import roaring_mask as rm

E = dict(enable=True)


class TestRoaring(unittest.TestCase):
    def rt(self, vals):
        data = rm.encode(vals, **E)
        self.assertEqual(rm.decode(data, **E), list(vals))
        self.assertEqual(rm.cardinality(data, **E), len(vals))
        return data

    def test_opt_in_required(self):
        for fn in (lambda: rm.encode([1]), lambda: rm.decode(b""),
                   lambda: rm.contains(b"", 1), lambda: rm.intersect(b"", b""),
                   lambda: rm.union(b"", b""), lambda: rm.cardinality(b""),
                   lambda: rm.container_stats(b"")):
            with self.assertRaises(rm.RoaringError):
                fn()

    def test_empty_and_single(self):
        self.rt([])
        self.rt([0])
        self.rt([2**32 - 1])

    def test_container_choices(self):
        sparse = list(range(0, 65536, 100))          # scattered -> array
        self.assertEqual(rm.container_stats(self.rt(sparse), **E)["array"], 1)
        block = list(range(1000, 30000))             # one run -> run
        st = rm.container_stats(self.rt(block), **E)
        self.assertEqual(st["run"], 1)
        self.assertLess(st["stored_bytes"], 100)
        dense = [i for i in range(65536) if i % 2 == 0]  # 32768 alt -> bitmap
        self.assertEqual(rm.container_stats(self.rt(dense), **E)["bitmap"], 1)
        full = list(range(65536))                    # full chunk -> 1 run
        self.assertEqual(rm.container_stats(self.rt(full), **E)["run"], 1)

    def test_multi_chunk_and_contains(self):
        vals = [1, 65535, 65536, 70000, 5 * 65536 + 3, 10**7]
        data = self.rt(vals)
        for v in vals:
            self.assertTrue(rm.contains(data, v, **E))
        for v in (0, 2, 65537, 10**7 + 1):
            self.assertFalse(rm.contains(data, v, **E))

    def test_set_ops_vs_python_set(self):
        rng = random.Random(97)
        for _ in range(30):
            a = sorted(rng.sample(range(300000), rng.randrange(0, 8000)))
            b = sorted(rng.sample(range(300000), rng.randrange(0, 8000)))
            da, db = rm.encode(a, **E), rm.encode(b, **E)
            self.assertEqual(rm.decode(rm.intersect(da, db, **E), **E),
                             sorted(set(a) & set(b)))
            self.assertEqual(rm.decode(rm.union(da, db, **E), **E),
                             sorted(set(a) | set(b)))

    def test_clustered_random_roundtrip(self):
        rng = random.Random(7)
        vals = set()
        for _ in range(200):
            s = rng.randrange(0, 2_000_000)
            vals.update(range(s, s + rng.randrange(1, 500)))
        self.rt(sorted(vals))

    def test_rejects_bad_input(self):
        for bad in ([2, 1], [1, 1], [-1], [2**32], [True], [1.5]):
            with self.assertRaises(rm.RoaringError):
                rm.encode(bad, **E)

    def test_fail_closed_decode(self):
        good = rm.encode(list(range(1000, 30000)), **E)
        cases = [b"", b"XXXX" + good[4:], good[:-1], good + b"\x00"]
        # non-canonical: same content forced into bitmap container
        lows = list(range(100))
        bm = bytearray(8192)
        for v in lows:
            bm[v >> 3] |= 1 << (v & 7)
        cases.append(rm._HDR.pack(rm.MAGIC, 1, 1) + rm._CHDR.pack(0, rm.T_BITMAP, 100) + bytes(bm))
        # cardinality mismatch in array
        cases.append(rm._HDR.pack(rm.MAGIC, 1, 1) + rm._CHDR.pack(0, rm.T_ARRAY, 3)
                     + struct.pack("<3H", 5, 5, 9))
        # adjacent runs (must merge)
        cases.append(rm._HDR.pack(rm.MAGIC, 1, 1) + rm._CHDR.pack(0, rm.T_RUN, 20)
                     + struct.pack("<H4H", 2, 0, 9, 10, 9))
        # chunk keys not increasing
        one = rm.encode([1, 65537], **E)
        cases.append(one[:9] + one[16:23] + one[9:16])
        for c in cases:
            with self.assertRaises(rm.RoaringError):
                rm.decode(c, **E)


if __name__ == "__main__":
    unittest.main()
