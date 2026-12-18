import hashlib
import random
import struct
import unittest

from hpsi.elias_fano_index import (
    HEADER, EliasFanoError, _canonical_l, _pack, access_index,
    decode_indices, describe, encode_indices)

E = {"enabled": True}


def rechecksum(blob):
    return blob[:-32] + hashlib.sha256(blob[:-32]).digest()


class TestEliasFano(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(EliasFanoError):
                encode_indices([1], 10, enabled=bad)
        blob = encode_indices([1], 10, **E)
        with self.assertRaises(EliasFanoError):
            decode_indices(blob)
        with self.assertRaises(EliasFanoError):
            access_index(blob, 0, enabled=1)

    def test_roundtrip_regimes(self):
        rng = random.Random(93)
        cases = [([], 1), ([0], 1), ([0], 10**6), (list(range(100)), 100),
                 (list(range(0, 1000, 2)), 1000),
                 (sorted(rng.sample(range(409600), 4096)), 409600),
                 (sorted(rng.sample(range(8192), 4096)), 8192),
                 ([2**31 - 1], 2**31)]
        for xs, u in cases:
            blob = encode_indices(xs, u, **E)
            self.assertEqual(decode_indices(blob, **E), tuple(xs))
            for i, x in enumerate(xs[::37]):
                self.assertEqual(access_index(blob, i * 37, **E), x)

    def test_access_every_index(self):
        rng = random.Random(7)
        xs = sorted(rng.sample(range(100000), 1000))
        blob = encode_indices(xs, 100000, **E)
        self.assertEqual([access_index(blob, i, **E) for i in range(len(xs))], xs)

    def test_invalid_inputs(self):
        for xs, u in [([1, 1], 10), ([2, 1], 10), ([-1], 10), ([10], 10),
                      ([True], 10), ([1.5], 10), ([1], 0), ([1], True),
                      ([1], 2**31 + 1), ("abc", 10), (None, 10)]:
            with self.assertRaises(EliasFanoError, msg=f"{xs} {u}"):
                encode_indices(xs, u, **E)

    def test_caps(self):
        with self.assertRaises(EliasFanoError):
            encode_indices(range(262145), 300000, **E)

    def test_tamper_and_trailing(self):
        blob = bytearray(encode_indices([3, 50, 999], 1000, **E))
        blob[30] ^= 1
        with self.assertRaises(EliasFanoError):
            decode_indices(bytes(blob), **E)
        good = encode_indices([3, 50, 999], 1000, **E)
        for bad in (good + b"\x00", good[:-1], b"", b"HPEF", None, 42):
            with self.assertRaises(EliasFanoError):
                decode_indices(bad, **E)

    def test_noncanonical_l_rejected_even_with_checksum(self):
        xs = [3, 50, 999]
        blob = _pack(xs, 1000, l=_canonical_l(3, 1000) + 1)
        with self.assertRaises(EliasFanoError):
            decode_indices(blob, **E)

    def test_directory_tamper_rejected_on_full_decode(self):
        rng = random.Random(1)
        xs = sorted(rng.sample(range(100000), 500))
        blob = bytearray(encode_indices(xs, 100000, **E))
        # directory sits just before the checksum; corrupt 2nd entry
        off = len(blob) - 32 - 4 * ((len(xs) + 63) // 64) + 4
        struct.pack_into(">I", blob, off,
                         struct.unpack_from(">I", blob, off)[0] + 1)
        with self.assertRaises(EliasFanoError):
            decode_indices(rechecksum(bytes(blob)), **E)

    def test_low_padding_rejected(self):
        xs = [1, 3]  # n*l not multiple of 8 for universe 16 (l=3)
        blob = bytearray(encode_indices(xs, 16, **E))
        magic, ver, l, n, u, hl, ll, ns = HEADER.unpack_from(blob)
        self.assertNotEqual((n * l) % 8, 0)
        blob[HEADER.size + hl + ll - 1] |= 0x80
        with self.assertRaises(EliasFanoError):
            decode_indices(rechecksum(bytes(blob)), **E)

    def test_access_bounds(self):
        blob = encode_indices([5, 9], 10, **E)
        for i in (-1, 2, True, 1.0, "0"):
            with self.assertRaises(EliasFanoError):
                access_index(blob, i, **E)
        empty = encode_indices([], 10, **E)
        with self.assertRaises(EliasFanoError):
            access_index(empty, 0, **E)
        self.assertEqual(decode_indices(empty, **E), ())

    def test_describe(self):
        xs = list(range(0, 409600, 100))
        d = describe(encode_indices(xs, 409600, **E), **E)
        self.assertEqual(d["downloaded_bytes"], 0)
        self.assertEqual(d["n"], len(xs))
        self.assertLess(d["total_bytes"], d["uint32_bytes"])
        self.assertLess(d["total_bytes"], d["bitmap_bytes"])


if __name__ == "__main__":
    unittest.main()
