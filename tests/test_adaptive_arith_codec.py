import random
import unittest

from hpsi.adaptive_arith_codec import decode_tile, encode_tile


def roundtrip(data: bytes):
    encoded, stats = encode_tile(data, opt_in=True)
    assert decode_tile(encoded, opt_in=True) == data
    return encoded, stats


class OptInTests(unittest.TestCase):
    def test_encode_requires_opt_in(self):
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(PermissionError):
                encode_tile(b"abc", opt_in=bad)

    def test_decode_requires_opt_in(self):
        encoded, _ = encode_tile(b"abcabcabc", opt_in=True)
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(PermissionError):
                decode_tile(encoded, opt_in=bad)

    def test_type_checks(self):
        with self.assertRaises(TypeError):
            encode_tile("abc", opt_in=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_tile("abc", opt_in=True)  # type: ignore[arg-type]


class RoundtripTests(unittest.TestCase):
    def test_empty_and_tiny(self):
        for data in (b"", b"\x00", b"ab", b"\xff\x00\xff"):
            roundtrip(data)

    def test_all_byte_values(self):
        roundtrip(bytes(range(256)) * 8)

    def test_random_seeds_and_alphabets(self):
        for seed in range(20):
            rng = random.Random(seed)
            for alphabet in (2, 4, 16, 256):
                data = bytes(rng.randrange(alphabet) for _ in range(2048))
                roundtrip(data)

    def test_markov_correlated(self):
        rng = random.Random(96)
        value, out = 16, bytearray()
        for _ in range(8192):
            out.append(value)
            value = max(0, min(31, value + rng.choice((0, 0, 0, 1, -1))))
        _, stats = roundtrip(bytes(out))
        self.assertEqual(stats.mode, "arithmetic")
        self.assertLess(stats.ratio, 0.40)

    def test_alternating(self):
        _, stats = roundtrip(b"\x03\x07" * 4096)
        self.assertEqual(stats.mode, "arithmetic")
        self.assertLess(stats.ratio, 0.10)

    def test_single_symbol_run(self):
        _, stats = roundtrip(b"\x05" * 8192)
        self.assertLess(stats.ratio, 0.05)

    def test_uniform_random_falls_back_to_stored(self):
        rng = random.Random(7)
        data = bytes(rng.randrange(256) for _ in range(8192))
        encoded, stats = roundtrip(data)
        self.assertEqual(stats.mode, "stored")
        self.assertLessEqual(len(encoded) - len(data), 16)

    def test_deterministic(self):
        data = bytes((i * 7) % 23 for i in range(4096))
        self.assertEqual(
            encode_tile(data, opt_in=True)[0], encode_tile(data, opt_in=True)[0]
        )

    def test_stats_consistent(self):
        data = b"\x01\x02" * 2048
        encoded, stats = roundtrip(data)
        self.assertEqual(stats.original_bytes, len(data))
        self.assertEqual(stats.encoded_bytes, len(encoded))
        self.assertEqual(stats.alphabet_size, 2)
        self.assertAlmostEqual(stats.ratio, len(encoded) / len(data))


class FailClosedTests(unittest.TestCase):
    def setUp(self):
        self.data = bytes((i * 3) % 17 for i in range(4096))
        self.encoded, stats = encode_tile(self.data, opt_in=True)
        assert stats.mode == "arithmetic"

    def test_bad_magic(self):
        with self.assertRaises(ValueError):
            decode_tile(b"XXXX" + self.encoded[4:], opt_in=True)

    def test_unknown_mode(self):
        bad = bytearray(self.encoded)
        bad[4] = 9
        with self.assertRaises(ValueError):
            decode_tile(bytes(bad), opt_in=True)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            decode_tile(self.encoded[:-10], opt_in=True)
        with self.assertRaises(ValueError):
            decode_tile(self.encoded[:6], opt_in=True)
        with self.assertRaises(ValueError):
            decode_tile(b"", opt_in=True)

    def test_trailing_bytes(self):
        with self.assertRaises(ValueError):
            decode_tile(self.encoded + b"\x00", opt_in=True)

    def test_corrupted_payload_crc(self):
        bad = bytearray(self.encoded)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_tile(bytes(bad), opt_in=True)

    def test_length_cap(self):
        with self.assertRaises(ValueError):
            decode_tile(self.encoded, opt_in=True, max_decoded=100)

    def test_empty_alphabet_bitmap(self):
        # header: magic4 mode1 len varint crc4 payloadlen varint bitmap32
        # locate bitmap by re-encoding a known small arithmetic tile is
        # brittle; instead zero the 32 bytes before the payload of a tile
        # whose payload we truncate-check separately.
        bad = bytearray(self.encoded)
        # bitmap sits after magic+mode+varint(4096=2B)+crc4+varint(payload)
        bitmap_start = 4 + 1 + 2 + 4 + 2
        for i in range(bitmap_start, bitmap_start + 32):
            bad[i] = 0
        with self.assertRaises(ValueError):
            decode_tile(bytes(bad), opt_in=True)


if __name__ == "__main__":
    unittest.main()
