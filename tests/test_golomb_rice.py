"""Tests for opt-in Golomb-Rice shadow slice (stdlib unittest)."""

import dataclasses
import random
import unittest

from hpsi.golomb_rice import (
    GolombRiceError,
    RiceEntry,
    decode,
    encode,
    encoded_bit_length,
    suggest_k,
    verify_entry,
    zigzag_decode,
    zigzag_encode,
)


class TestGolombRice(unittest.TestCase):
    def test_roundtrip_various_k(self):
        rng = random.Random(87)
        vals = [rng.randrange(0, 500) for _ in range(1000)]
        for k in (0, 1, 2, 3, 5, 8, 16):
            entry = encode(vals, k, enabled=True)
            self.assertEqual(decode(entry, enabled=True), vals)
            self.assertEqual(entry.bit_length,
                             encoded_bit_length(vals, k, enabled=True))
            self.assertEqual(entry.downloaded_bytes, 0)
            self.assertIs(entry.shadow, True)

    def test_known_codeword(self):
        # v=5, k=2: q=1 -> unary "10", remainder 1 -> "01" => bits 1001.
        entry = encode([5], 2, enabled=True)
        self.assertEqual(entry.bit_length, 4)
        self.assertEqual(entry.payload, bytes([0b10010000]))
        self.assertEqual(decode(entry, enabled=True), [5])

    def test_zero_is_one_bit_at_k0(self):
        entry = encode([0] * 64, 0, enabled=True)
        self.assertEqual(entry.bit_length, 64)
        self.assertEqual(decode(entry, enabled=True), [0] * 64)

    def test_max_value_roundtrip(self):
        vals = [(1 << 24) - 1, 0, 1]
        entry = encode(vals, 16, enabled=True)
        self.assertEqual(decode(entry, enabled=True), vals)

    def test_zigzag(self):
        for v in (0, -1, 1, -2, 2, -1000, 1000):
            self.assertEqual(zigzag_decode(zigzag_encode(v)), v)
        self.assertEqual([zigzag_encode(v) for v in (0, -1, 1, -2, 2)],
                         [0, 1, 2, 3, 4])
        with self.assertRaises(GolombRiceError):
            zigzag_encode(True)
        with self.assertRaises(GolombRiceError):
            zigzag_decode(-1)

    def test_suggest_k_monotone_in_mean(self):
        small = suggest_k([1] * 100, enabled=True)
        big = suggest_k([1000] * 100, enabled=True)
        self.assertLess(small, big)
        self.assertEqual(suggest_k([0] * 10, enabled=True), 0)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(GolombRiceError):
                encode([1], 1, enabled=bad)
        entry = encode([1], 1, enabled=True)
        with self.assertRaises(GolombRiceError):
            decode(entry)  # default off

    def test_invalid_values(self):
        for bad in ([], [1] * 8193, [-1], [1 << 24], [True], [1.5], ["1"],
                    "abc", b"\x01", None, 5):
            with self.assertRaises(GolombRiceError):
                encode(bad, 1, enabled=True)

    def test_invalid_k(self):
        for bad in (-1, 17, True, 1.5, "2"):
            with self.assertRaises(GolombRiceError):
                encode([1], bad, enabled=True)

    def test_tampered_entry_rejected(self):
        entry = encode([3, 1, 4], 1, enabled=True)
        for change in ({"kind": "x"}, {"shadow": False},
                       {"downloaded_bytes": 1}, {"count": 2},
                       {"bit_length": entry.bit_length + 8},
                       {"payload": entry.payload + b"\x00"}):
            bad = dataclasses.replace(entry, **change)
            with self.assertRaises(GolombRiceError):
                decode(bad, enabled=True)

    def test_nonzero_padding_rejected(self):
        entry = encode([5], 2, enabled=True)  # 4 bits, 4 pad bits
        bad = dataclasses.replace(entry, payload=bytes([0b10010001]))
        with self.assertRaises(GolombRiceError):
            decode(bad, enabled=True)

    def test_truncated_and_trailing_rejected(self):
        entry = encode([10, 20, 30], 2, enabled=True)
        trunc = dataclasses.replace(
            entry, bit_length=entry.bit_length - 1,
            payload=entry.payload[: (entry.bit_length - 1 + 7) // 8])
        with self.assertRaises(GolombRiceError):
            decode(trunc, enabled=True)
        # Claim one extra zero bit: decode finishes before bit_length.
        extra_bits = entry.bit_length + 1
        payload = bytearray((extra_bits + 7) // 8)
        payload[: len(entry.payload)] = entry.payload
        trail = dataclasses.replace(entry, bit_length=extra_bits,
                                    payload=bytes(payload))
        with self.assertRaises(GolombRiceError):
            decode(trail, enabled=True)

    def test_unary_overflow_rejected(self):
        # k=0, count=1, payload of 30 one-bits then zero: q=30 > cap>>0? no,
        # cap is 2^24-1 so use bit_length forcing q beyond a small cap via
        # k=16: max_q = 255; 300 one-bits must be refused.
        bits = [1] * 300 + [0] + [0] * 16
        payload = bytearray((len(bits) + 7) // 8)
        for i, b in enumerate(bits):
            if b:
                payload[i // 8] |= 1 << (7 - (i % 8))
        entry = RiceEntry(kind="golomb_rice_shadow", shadow=True,
                          downloaded_bytes=0, count=1, k=16,
                          bit_length=len(bits), payload=bytes(payload))
        with self.assertRaises(GolombRiceError):
            decode(entry, enabled=True)

    def test_verify_entry(self):
        vals = [0, 5, 5, 100]
        entry = encode(vals, 2, enabled=True)
        self.assertTrue(verify_entry(entry, vals, enabled=True))
        with self.assertRaises(GolombRiceError):
            verify_entry(entry, [0, 5, 5, 101], enabled=True)
        flipped = dataclasses.replace(
            entry, payload=bytes([entry.payload[0] ^ 0x80]) + entry.payload[1:])
        with self.assertRaises(GolombRiceError):
            verify_entry(flipped, vals, enabled=True)

    def test_wrong_k_does_not_silently_roundtrip(self):
        vals = [100] * 50
        entry = encode(vals, 6, enabled=True)
        wrong = dataclasses.replace(entry, k=0)
        try:
            out = decode(wrong, enabled=True)
        except GolombRiceError:
            out = None
        self.assertNotEqual(out, vals)


if __name__ == "__main__":
    unittest.main()
