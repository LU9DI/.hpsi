"""Conditional/spatial rANS decoders reuse cached per-context tables.

Lossless: cached decode must be bit-identical, a mutated freq table
must key differently (no poisoning), invalid streams still fail.
"""
import unittest

import numpy as np

from hpsi import entropy


class ConditionalDecodeTableCache(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261217)
        self.codes = rng.integers(0, 256, (48, 64), dtype=np.uint8)
        self.prev = rng.integers(0, 256, (48, 64), dtype=np.uint8)

    def test_bit_identical_all_modes_warm(self):
        s, f = entropy.encode_plane_conditional(self.codes, self.prev)
        for _ in range(3):
            self.assertTrue(np.array_equal(
                entropy.decode_plane_conditional(s, f, self.prev),
                self.codes.ravel()))
        for enc, dec in [(entropy.encode_plane_spatial,
                          entropy.decode_plane_spatial),
                         (entropy.encode_plane_spatial_above,
                          entropy.decode_plane_spatial_above)]:
            stream, freq = enc(self.codes)
            for _ in range(3):
                self.assertTrue(np.array_equal(
                    dec(stream, freq, self.codes.shape), self.codes))

    def test_mutated_freq_not_poisoned(self):
        s, f = entropy.encode_plane_conditional(self.codes, self.prev)
        entropy.decode_plane_conditional(s, f, self.prev)
        other = np.roll(self.codes, 1, axis=1)
        s2, f2 = entropy.encode_plane_conditional(other, self.prev)
        self.assertTrue(np.array_equal(
            entropy.decode_plane_conditional(s2, f2, self.prev),
            other.ravel()))
        self.assertTrue(np.array_equal(
            entropy.decode_plane_conditional(s, f, self.prev),
            self.codes.ravel()))

    def test_fail_closed(self):
        s, f = entropy.encode_plane_spatial(self.codes)
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial(s[:-1], f, self.codes.shape)
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial(s + b"\x00", f,
                                         self.codes.shape)
        bad = f.copy(); bad[0, 0] += 1
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial(s, bad, self.codes.shape)


if __name__ == "__main__":
    unittest.main()
