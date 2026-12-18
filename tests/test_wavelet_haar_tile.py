import random
import struct
import unittest

from hpsi.wavelet_haar_tile import (
    MAGIC, WaveletError, coefficient_stats, decode_tile, encode_tile, plan_tile)

EN = {"enabled": True}


class WaveletHaarTileTests(unittest.TestCase):
    def test_opt_in_strict(self):
        data = bytes([1, 2, 3, 4])
        for bad in (False, 1, "true", None):
            with self.assertRaises(WaveletError):
                encode_tile(data, row_len=4, enabled=bad)
            with self.assertRaises(WaveletError):
                plan_tile(data, row_len=4, enabled=bad)
            with self.assertRaises(WaveletError):
                coefficient_stats(data, row_len=4, enabled=bad)
        blob = encode_tile(data, row_len=4, levels=2, **EN).blob
        with self.assertRaises(WaveletError):
            decode_tile(blob)  # default off

    def test_exact_roundtrip_all_modes_and_shapes(self):
        rng = random.Random(61)
        for row_len in (1, 2, 3, 5, 16, 17, 255, 256, 257):
            for levels in range(0, 9):
                data = bytes(rng.randrange(256) for _ in range(row_len * 3))
                try:
                    enc = encode_tile(data, row_len=row_len, levels=levels, **EN)
                except WaveletError:
                    continue  # levels beyond shape cap: covered separately
                self.assertEqual(decode_tile(enc.blob, **EN), data)
                for mode in ("raw", "varint", "sparse", "sparse_gap"):
                    enc = encode_tile(data, row_len=row_len, levels=levels,
                                      mode=mode, **EN)
                    self.assertEqual(enc.mode, mode)
                    self.assertEqual(decode_tile(enc.blob, **EN), data)

    def test_empty_and_list_input(self):
        enc = encode_tile(b"", row_len=0, levels=0, **EN)
        self.assertEqual(decode_tile(enc.blob, **EN), b"")
        enc = encode_tile([0, 255, 128, 128], row_len=4, levels=2, **EN)
        self.assertEqual(decode_tile(enc.blob, **EN), bytes([0, 255, 128, 128]))

    def test_constant_tile_compresses_and_iid_falls_back(self):
        const = encode_tile(bytes([7]) * 65536, row_len=256, levels=6, **EN)
        self.assertEqual(const.mode, "sparse_gap")
        self.assertLess(const.ratio, 0.05)
        self.assertEqual(const.nonzero_details, 0)
        rng = random.Random(7)
        iid = bytes(rng.randrange(256) for _ in range(65536))
        enc = encode_tile(iid, row_len=256, levels=6, **EN)
        self.assertEqual(enc.mode, "raw")          # honest negative: no gain
        self.assertGreater(enc.ratio, 1.0)         # header overhead only
        self.assertLess(enc.ratio, 1.001)
        plan = plan_tile(iid, row_len=256, levels=6, budget_ratio=0.9, **EN)
        self.assertFalse(plan.within_budget)
        self.assertEqual(plan.best_mode, "raw")

    def test_plan_sizes_match_encode(self):
        rng = random.Random(3)
        data = bytes(max(0, min(255, 128 + rng.randint(-2, 2)))
                     for _ in range(4096))
        plan = plan_tile(data, row_len=128, levels=5, **EN)
        for mode, size in plan.sizes.items():
            enc = encode_tile(data, row_len=128, levels=5, mode=mode, **EN)
            self.assertEqual(enc.encoded_bytes, size)
        self.assertEqual(plan.downloaded_bytes, 0)

    def test_invalid_inputs_fail_closed(self):
        cases = [
            (bytes([1, 2, 3]), {"row_len": 2}),                    # not dividing
            (bytes([1, 2]), {"row_len": 2, "levels": 9}),          # levels cap
            (bytes([1, 2]), {"row_len": True}),
            (bytes([1, 2]), {"row_len": 2, "levels": -1}),
            ([0, 256], {"row_len": 2}),
            ([0, True], {"row_len": 2}),
            ("ab", {"row_len": 2}),
            (bytes([1, 2]), {"row_len": 2, "mode": "zip"}),
        ]
        for codes, kw in cases:
            with self.assertRaises(WaveletError):
                encode_tile(codes, enabled=True, **kw)
        with self.assertRaises(WaveletError):
            plan_tile(b"\x01\x02", row_len=2, budget_ratio=0, **EN)
        with self.assertRaises(WaveletError):
            plan_tile(b"\x01\x02", row_len=2, budget_ratio=float("nan"), **EN)

    def test_corrupt_payloads_rejected(self):
        data = bytes([10] * 64 + [200] * 64)
        blob = encode_tile(data, row_len=128, levels=4, **EN).blob
        with self.assertRaises(WaveletError):
            decode_tile(blob[:-1], **EN)                 # truncated
        with self.assertRaises(WaveletError):
            decode_tile(blob + b"\x00", **EN)            # trailing
        with self.assertRaises(WaveletError):
            decode_tile(b"NOPE" + blob[4:], **EN)        # bad magic
        flipped = bytearray(blob)
        flipped[-1] ^= 0xFF
        with self.assertRaises(WaveletError):
            decode_tile(bytes(flipped), **EN)            # CRC / range
        with self.assertRaises(WaveletError):
            decode_tile("not-bytes", **EN)
        with self.assertRaises(WaveletError):
            decode_tile(b"", **EN)

    def test_forged_header_fields_rejected(self):
        data = bytes(range(64))
        blob = bytearray(encode_tile(data, row_len=64, levels=3,
                                     mode="varint", **EN).blob)
        header = struct.Struct(">8sBBIIII")
        magic, mode, levels, row_len, n, plen, crc = header.unpack(blob[:26])
        for forged in (
            header.pack(magic, 99, levels, row_len, n, plen, crc),   # mode
            header.pack(magic, mode, levels, 7, n, plen, crc),       # shape
            header.pack(magic, mode, levels, row_len, n + 64, plen, crc),
            header.pack(magic, mode, levels, row_len, n, plen + 1, crc),
            header.pack(magic, mode, levels, row_len, n, plen, crc ^ 1),
        ):
            with self.assertRaises(WaveletError):
                decode_tile(forged + bytes(blob[26:]), **EN)
        self.assertTrue(blob.startswith(MAGIC))

    def test_noncanonical_varint_and_sparse_zero_rejected(self):
        # Hand-forge a varint-mode tile: row_len=2, levels=1, n=2.
        # approx=1 coeff, detail=1 coeff; encode approx non-canonically.
        header = struct.Struct(">8sBBIIII")
        payload = b"\x80\x00\x00"  # 0 in two bytes (non-canonical), then 0
        blob = header.pack(MAGIC, 1, 1, 2, 2, len(payload), 0) + payload
        with self.assertRaises(WaveletError):
            decode_tile(blob, **EN)
        # sparse_gap claiming a nonzero detail whose value is zero.
        payload = bytes([5]) + b"\x01\x01\x00"  # approx, count=1, gap=1, d=0
        blob = header.pack(MAGIC, 3, 1, 2, 2, len(payload), 0) + payload
        with self.assertRaises(WaveletError):
            decode_tile(blob, **EN)
        # sparse bitmap with nonzero padding bits (detail_total=1).
        payload = bytes([5]) + b"\x02"          # bit1 is padding here
        blob = header.pack(MAGIC, 2, 1, 2, 2, len(payload), 0) + payload
        with self.assertRaises(WaveletError):
            decode_tile(blob, **EN)

    def test_stats(self):
        stats = coefficient_stats(bytes([9]) * 256, row_len=256, levels=4, **EN)
        self.assertEqual(stats["zero_detail_fraction"], 1.0)
        self.assertEqual(stats["max_abs_detail"], 0)
        self.assertEqual(stats["downloaded_bytes"], 0)
        alt = coefficient_stats(bytes([0, 255]) * 128, row_len=256,
                                levels=1, **EN)
        self.assertEqual(alt["max_abs_detail"], 255)
        self.assertEqual(alt["zero_detail_fraction"], 0.0)


if __name__ == "__main__":
    unittest.main()
