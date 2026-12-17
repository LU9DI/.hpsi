"""rANS decode table cache: bit-identical output, no cache poisoning."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import entropy


class TestDecodeTableCache(unittest.TestCase):
    def setUp(self):
        entropy._decode_tables.cache_clear()
        rng = np.random.default_rng(7)
        self.plane = rng.integers(0, 32, size=8192, dtype=np.uint8)
        self.stream, self.freq = entropy.encode_plane(self.plane)

    def test_cold_and_warm_bit_identical_and_cached(self):
        cold = entropy.decode_plane(self.stream, self.freq, self.plane.size)
        hits_before = entropy._decode_tables.cache_info().hits
        warm = entropy.decode_plane(self.stream, self.freq, self.plane.size)
        self.assertTrue(np.array_equal(cold, self.plane))
        self.assertTrue(np.array_equal(warm, self.plane))
        self.assertGreater(entropy._decode_tables.cache_info().hits,
                           hits_before)

    def test_mutated_freq_does_not_poison_cache(self):
        entropy.decode_plane(self.stream, self.freq, self.plane.size)
        other = rng_plane = np.random.default_rng(8).integers(
            0, 256, size=8192, dtype=np.uint8)
        stream2, freq2 = entropy.encode_plane(other)
        self.assertTrue(np.array_equal(
            entropy.decode_plane(stream2, freq2, other.size), other))
        self.assertTrue(np.array_equal(
            entropy.decode_plane(self.stream, self.freq, self.plane.size),
            self.plane))

    def test_invalid_freq_and_truncation_still_fail_closed(self):
        bad = self.freq.copy()
        bad[0] += 1
        with self.assertRaises(ValueError):
            entropy.decode_plane(self.stream, bad, self.plane.size)
        with self.assertRaises(ValueError):
            entropy.decode_plane(self.stream[:-1], self.freq,
                                 self.plane.size)
        with self.assertRaises(ValueError):
            entropy.decode_plane(self.stream + b"\x00", self.freq,
                                 self.plane.size)


if __name__ == "__main__":
    unittest.main()
