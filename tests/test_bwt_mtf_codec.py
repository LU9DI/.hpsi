"""Tests for hpsi_bwt_mtf_codec (stdlib unittest, synthetic only)."""
import random
import unittest

from hpsi.bwt_mtf_codec import (
    MAGIC,
    MAX_TILE_BYTES,
    BwtMtfError,
    decode_tile,
    encode_tile,
)


def enc(data):
    return encode_tile(data, enabled=True)


def dec(payload):
    return decode_tile(payload, enabled=True)


class RoundtripTest(unittest.TestCase):
    def test_empty_and_single(self):
        for data in (b"", b"\x00", b"\xff", b"a"):
            self.assertEqual(dec(enc(data).payload), data)

    def test_periodic_and_runs(self):
        for data in (b"abababab" * 64, b"\x07" * 4096, b"abc" * 1000,
                     bytes(range(256)) * 4):
            self.assertEqual(dec(enc(data).payload), data)

    def test_random_and_structured(self):
        rng = random.Random(92)
        cases = [
            bytes(rng.randrange(256) for _ in range(2048)),
            bytes(rng.choice(b"\x00\x00\x00\x01\x02\x03") for _ in range(4096)),
            b"".join(bytes([i % 16]) * rng.randrange(1, 40) for i in range(200)),
        ]
        for data in cases:
            self.assertEqual(dec(enc(data).payload), data)

    def test_downloaded_bytes_zero_and_stats(self):
        tile = enc(b"\x01\x02\x03" * 500)
        self.assertEqual(tile.downloaded_bytes, 0)
        self.assertEqual(tile.original_len, 1500)
        self.assertGreater(tile.mtf_zero_fraction, 0.5)
        self.assertLess(tile.payload_bytes, tile.original_len)

    def test_bytearray_accepted_not_mutated(self):
        data = bytearray(b"hello hello hello")
        self.assertEqual(dec(enc(data).payload), bytes(data))
        self.assertEqual(data, bytearray(b"hello hello hello"))


class FailClosedTest(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(BwtMtfError):
                encode_tile(b"abc", enabled=bad)
            with self.assertRaises(BwtMtfError):
                decode_tile(b"abc", enabled=bad)
        with self.assertRaises(BwtMtfError):
            encode_tile(b"abc")  # default off

    def test_bad_input_types_and_size(self):
        for bad in ("abc", [1, 2], 123, None, True):
            with self.assertRaises(BwtMtfError):
                enc(bad)
        with self.assertRaises(BwtMtfError):
            enc(b"\x00" * (MAX_TILE_BYTES + 1))

    def test_tampered_payloads(self):
        good = enc(b"structured structured data 1234" * 8).payload
        cases = [
            b"",
            b"NOPE" + good[4:],                      # bad magic
            good[:10],                               # truncated header
            good[:-1],                               # truncated body
            good + b"\x01",                          # trailing byte
            MAGIC + (10**9).to_bytes(4, "big") + good[len(MAGIC) + 4:],
            MAGIC + good[len(MAGIC):len(MAGIC) + 4]
            + (10**6).to_bytes(4, "big") + good[len(MAGIC) + 8:],  # bad primary
        ]
        for payload in cases:
            with self.assertRaises(BwtMtfError, msg=payload[:24]):
                dec(payload)

    def test_noncanonical_varint_and_bad_run(self):
        # original_len=3 -> n=4 MTF values; body: non-canonical 0x80 0x00
        payload = MAGIC + (3).to_bytes(4, "big") + (0).to_bytes(4, "big") \
            + b"\x80\x00"
        with self.assertRaises(BwtMtfError):
            dec(payload)
        # zero run longer than n
        payload = MAGIC + (3).to_bytes(4, "big") + (0).to_bytes(4, "big") \
            + b"\x00\x05"
        with self.assertRaises(BwtMtfError):
            dec(payload)
        # MTF value 257 (varint 0x81 0x02) out of alphabet
        payload = MAGIC + (3).to_bytes(4, "big") + (0).to_bytes(4, "big") \
            + b"\x81\x02"
        with self.assertRaises(BwtMtfError):
            dec(payload)


if __name__ == "__main__":
    unittest.main()
