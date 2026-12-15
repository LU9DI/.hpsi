"""Pre-gate purpose evidence (NOT a gate approval).

Historical D-15AC definitions were later adopted with changes
(see docs/decisions/2026-12-15-d15ac-adoption-with-changes.md);
this evidence predates that adoption and approves no gate.
This demonstrates end-goal properties that need no gate definition:
per-block summaries from metadata only, mathematical item location,
bounded reads, integrity, and byte-reproducible builds.
"""
import hashlib
import io
import struct
import unittest

from hpsi import HpsiReader, TensorInput, build_container


class CountingBytesIO(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def sample():
    weights = struct.pack("<256f", *[i * 0.5 for i in range(256)])
    return build_container(
        [TensorInput("w", (16, 16), "f32", weights)], block_size=64), weights


class PreGatePurposeEvidenceTests(unittest.TestCase):
    def test_reproducible_build(self):
        a, _ = sample()
        b, _ = sample()
        self.assertEqual(a, b)
        self.assertEqual(hashlib.sha256(a).hexdigest(),
                         hashlib.sha256(b).hexdigest())

    def test_all_block_summaries_metadata_only_and_integrity(self):
        data, weights = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            self.assertLess(after_open, len(data))  # never whole file
            summaries = [reader.block_summary("w", i) for i in range(16)]
            self.assertEqual(handle.bytes_read, after_open)  # 0 payload B
            self.assertEqual([s["logical_offset"] for s in summaries],
                             [i * 64 for i in range(16)])
            self.assertEqual(sum(s["logical_length"] for s in summaries),
                             len(weights))
            self.assertEqual(reader.verify(), 16)  # CRC all blocks

    def test_locate_math_and_bounded_item_read(self):
        data, _ = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            loc = reader.locate("w", (15, 15))  # flat 255, byte 1020
            self.assertEqual((loc["flat_index"], loc["byte_offset"],
                              loc["block_index"], loc["offset_in_block"]),
                             (255, 1020, 15, 60))
            self.assertEqual(handle.bytes_read, after_open)
            self.assertEqual(reader.read_item("w", (15, 15)),
                             struct.pack("<f", 127.5))
            self.assertEqual(handle.bytes_read - after_open, 64)  # 1 block

    def test_corruption_detected_by_verify(self):
        data, _ = sample()
        bad = bytearray(data)
        bad[-1] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(bad))) as reader:
            with self.assertRaises(Exception):
                reader.verify()


if __name__ == "__main__":
    unittest.main()
