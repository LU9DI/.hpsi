"""Tests for hpsi_lzss_tile_codec (night95). unittest, stdlib only."""
import random
import unittest

from hpsi.lzss_tile_codec import MODE_LZSS, MODE_STORED, decode_tile, encode_tile


def rt(data: bytes) -> bytes:
    enc, _ = encode_tile(data, opt_in=True)
    return decode_tile(enc, opt_in=True)


class TestOptInFailClosed(unittest.TestCase):
    def test_encode_requires_opt_in(self):
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(PermissionError):
                encode_tile(b"abc", opt_in=bad)

    def test_decode_requires_opt_in(self):
        enc, _ = encode_tile(b"abcabcabc", opt_in=True)
        with self.assertRaises(PermissionError):
            decode_tile(enc)
        with self.assertRaises(PermissionError):
            decode_tile(enc, opt_in=1)

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            encode_tile("abc", opt_in=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_tile(123, opt_in=True)  # type: ignore[arg-type]


class TestRoundtripExact(unittest.TestCase):
    def test_empty_and_tiny(self):
        for data in (b"", b"\x00", b"ab", b"aaa", b"abcd"):
            self.assertEqual(rt(data), data)

    def test_all_byte_values(self):
        data = bytes(range(256)) * 4
        self.assertEqual(rt(data), data)

    def test_runs_overlap_match(self):
        data = b"\x07" * 5000
        enc, stats = encode_tile(data, opt_in=True)
        self.assertEqual(decode_tile(enc, opt_in=True), data)
        self.assertEqual(stats.mode, MODE_LZSS)
        # Format floor: 2-byte match token (+flag) per <=18 bytes => ~0.12.
        # (Benchmark criterion C3 <=0.05 pre-declared and FAILED; see manifest.)
        self.assertLess(stats.ratio, 0.13)

    def test_repetitive_rows(self):
        rng = random.Random(95)
        row = bytes(rng.randrange(16) for _ in range(128))
        data = b"".join(row if i % 5 else bytes(rng.randrange(16) for _ in range(128))
                        for i in range(64))
        enc, stats = encode_tile(data, opt_in=True)
        self.assertEqual(decode_tile(enc, opt_in=True), data)
        self.assertLess(stats.ratio, 0.40)

    def test_random_falls_back_to_stored(self):
        rng = random.Random(1)
        data = bytes(rng.randrange(256) for _ in range(4096))
        enc, stats = encode_tile(data, opt_in=True)
        self.assertEqual(decode_tile(enc, opt_in=True), data)
        self.assertEqual(stats.mode, MODE_STORED)
        self.assertEqual(stats.encoded_bytes, stats.original_bytes + stats.header_bytes)

    def test_random_seeds_roundtrip(self):
        for seed in range(20):
            rng = random.Random(seed)
            alphabet = rng.choice([2, 4, 16, 256])
            data = bytes(rng.randrange(alphabet) for _ in range(rng.randrange(0, 3000)))
            self.assertEqual(rt(data), data, f"seed={seed}")

    def test_repeat_beyond_window_still_exact(self):
        rng = random.Random(7)
        block = bytes(rng.randrange(256) for _ in range(64))
        filler = bytes(rng.randrange(256) for _ in range(5000))
        data = block + filler + block  # repeat distance > 4096 window
        self.assertEqual(rt(data), data)

    def test_deterministic(self):
        data = b"pattern-0123456789" * 200
        self.assertEqual(encode_tile(data, opt_in=True)[0],
                         encode_tile(data, opt_in=True)[0])

    def test_stats_consistent(self):
        data = b"abcabcabcabc" * 100
        enc, stats = encode_tile(data, opt_in=True)
        self.assertEqual(stats.encoded_bytes, len(enc))
        self.assertEqual(stats.literals + stats.matched_bytes, len(data))
        self.assertGreater(stats.matches, 0)


class TestMalformedFailsClosed(unittest.TestCase):
    def setUp(self):
        self.enc, _ = encode_tile(b"hello hello hello hello world" * 10, opt_in=True)

    def test_bad_magic(self):
        with self.assertRaises(ValueError):
            decode_tile(b"XXXX" + self.enc[4:], opt_in=True)

    def test_unknown_mode(self):
        bad = self.enc[:4] + bytes([9]) + self.enc[5:]
        with self.assertRaises(ValueError):
            decode_tile(bad, opt_in=True)

    def test_truncated(self):
        for cut in (0, 3, 5, len(self.enc) // 2, len(self.enc) - 1):
            with self.assertRaises(ValueError, msg=f"cut={cut}"):
                decode_tile(self.enc[:cut], opt_in=True)

    def test_trailing_bytes(self):
        with self.assertRaises(ValueError):
            decode_tile(self.enc + b"\x00", opt_in=True)

    def test_corrupted_payload_crc(self):
        bad = bytearray(self.enc)
        bad[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            decode_tile(bytes(bad), opt_in=True)

    def test_declared_length_cap(self):
        with self.assertRaises(ValueError):
            decode_tile(self.enc, opt_in=True, max_decoded=10)

    def test_offset_beyond_output(self):
        # Hand-craft: magic, mode=1, len=3, crc=0, flag=0x00, match offset=4096.
        import binascii
        payload = bytes([0x00, 0xFF, 0xF0])
        crafted = b"HZL1" + bytes([1, 3]) + binascii.crc32(b"aaa").to_bytes(4, "big") + payload
        with self.assertRaises(ValueError):
            decode_tile(crafted, opt_in=True)


if __name__ == "__main__":
    unittest.main()
