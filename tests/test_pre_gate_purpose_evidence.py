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

from hpsi import ChecksumError, HpsiReader, TensorInput, build_container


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

    def test_multi_tensor_uneven_partition_tiles_exactly(self):
        # 40 B and 56 B at block_size=16: last blocks are short (8 B);
        # summaries must tile each tensor with no gap/overlap, metadata-only.
        a = TensorInput("a", (10,), "f32", struct.pack("<10f", *range(10)))
        b = TensorInput("b", (7,), "i64", struct.pack("<7q", *range(7)))
        data = build_container([a, b], block_size=16)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for name, total, lengths in (("a", 40, [16, 16, 8]),
                                         ("b", 56, [16, 16, 16, 8])):
                sums = [reader.block_summary(name, i)
                        for i in range(len(lengths))]
                self.assertEqual([s["logical_length"] for s in sums], lengths)
                self.assertEqual([s["logical_offset"] for s in sums],
                                 [sum(lengths[:i]) for i in range(len(lengths))])
                self.assertEqual(sum(lengths), total)
            self.assertEqual(handle.bytes_read, after_open)
            self.assertEqual(reader.verify(), 7)
            self.assertEqual(reader.read_tensor("a"), a.data)
            self.assertEqual(reader.read_tensor("b"), b.data)

    def test_reproducible_regardless_of_input_order(self):
        a = TensorInput("a", (10,), "f32", struct.pack("<10f", *range(10)))
        b = TensorInput("b", (7,), "i64", struct.pack("<7q", *range(7)))
        self.assertEqual(build_container([a, b], block_size=16),
                         build_container([b, a], block_size=16))

    def test_cross_block_range_reads_only_overlapping_blocks(self):
        raw = struct.pack("<10f", *range(10))
        data = build_container([TensorInput("a", (10,), "f32", raw)],
                               block_size=16)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            self.assertEqual(reader.read_range("a", 14, 6), raw[14:20])
            # Spans blocks 0+1 only: 32 payload bytes, never block 2.
            self.assertEqual(handle.bytes_read - after_open, 32)

    def test_corruption_isolated_to_affected_block(self):
        a = TensorInput("a", (10,), "f32", struct.pack("<10f", *range(10)))
        b = TensorInput("b", (7,), "i64", struct.pack("<7q", *range(7)))
        data = bytearray(build_container([a, b], block_size=16))
        with HpsiReader(io.BytesIO(bytes(data))) as reader:
            victim = reader.block_summary("a", 1)["payload_offset"]
        data[victim] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(data))) as reader:
            with self.assertRaises(ChecksumError):
                reader.read_tensor_block("a", 1)
            # Unaffected blocks/tensors stay readable and exact.
            self.assertEqual(reader.read_tensor_block("a", 0), a.data[:16])
            self.assertEqual(reader.read_tensor("b"), b.data)
            with self.assertRaises(ChecksumError):
                reader.verify()

    def test_locate_every_element_3d_uneven_oracle(self):
        # Shape (3,5,4) f32 = 60 elements / 240 B, block_size=28 (not a
        # multiple of the 4 B element stride pattern per row): every
        # coordinate must match independent row-major arithmetic.
        raw = struct.pack("<60f", *[i * 1.5 for i in range(60)])
        data = build_container([TensorInput("w", (3, 5, 4), "f32", raw)],
                               block_size=28)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for i in range(3):
                for j in range(5):
                    for k in range(4):
                        flat = (i * 5 + j) * 4 + k
                        loc = reader.locate("w", (i, j, k))
                        self.assertEqual(loc["flat_index"], flat)
                        self.assertEqual(loc["byte_offset"], flat * 4)
                        self.assertEqual(loc["block_index"],
                                         (flat * 4) // 28)
                        self.assertEqual(loc["offset_in_block"],
                                         (flat * 4) % 28)
            self.assertEqual(handle.bytes_read, after_open)  # metadata only
            self.assertEqual(reader.read_item("w", (2, 4, 3)),
                             struct.pack("<f", 59 * 1.5))

    def test_locate_payload_offset_points_at_real_bytes(self):
        # Independent oracle: bytes at locate()'s payload_offset in the
        # raw file must equal the element bytes (single-block elements).
        data, weights = sample()
        with HpsiReader(io.BytesIO(data)) as reader:
            for i in range(16):
                for j in range(16):
                    loc = reader.locate("w", (i, j))
                    off = loc["payload_offset"]
                    self.assertEqual(data[off:off + 4],
                                     weights[loc["byte_offset"]:
                                             loc["byte_offset"] + 4])

    def test_item_straddling_block_boundary_reads_two_blocks_only(self):
        # block_size=6, f32 element 1 spans bytes 4..8 across blocks 0+1.
        raw = struct.pack("<4f", *range(4))
        data = build_container([TensorInput("a", (4,), "f32", raw)],
                               block_size=6)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            self.assertEqual(reader.read_item("a", (1,)), raw[4:8])
            self.assertEqual(handle.bytes_read - after_open, 12)  # 2 blocks
            self.assertEqual(reader.read_item("a", (3,)), raw[12:16])
            self.assertEqual(handle.bytes_read - after_open, 16)  # +short blk

    def test_iter_tensor_blocks_is_lazy_and_incremental(self):
        data, weights = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            it = reader.iter_tensor_blocks("w")
            self.assertEqual(handle.bytes_read, after_open)  # nothing yet
            self.assertEqual(next(it), weights[:64])
            self.assertEqual(handle.bytes_read - after_open, 64)
            self.assertEqual(b"".join(it), weights[64:])
            self.assertEqual(handle.bytes_read - after_open, len(weights))

    def test_invalid_access_fails_closed_without_payload_read(self):
        data, _ = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for bad in (lambda: reader.locate("w", (16, 0)),
                        lambda: reader.locate("w", (0,)),
                        lambda: reader.locate_flat("w", 256),
                        lambda: reader.locate_flat("w", True),
                        lambda: reader.read_range("w", 1020, 8),
                        lambda: reader.read_range("w", -1, 4),
                        lambda: reader.read_tensor_block("w", 16),
                        lambda: reader.block_summary("nope", 0)):
                with self.assertRaises(KeyError):
                    bad()
            self.assertEqual(handle.bytes_read, after_open)
            self.assertEqual(reader.read_range("w", 1024, 0), b"")
            self.assertEqual(handle.bytes_read, after_open)

    def test_metadata_consistent_and_payload_free(self):
        a = TensorInput("a", (10,), "f32", struct.pack("<10f", *range(10)))
        b = TensorInput("b", (7,), "i64", struct.pack("<7q", *range(7)))
        data = build_container([b, a], block_size=16)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            meta = reader.metadata()
            self.assertEqual(handle.bytes_read, after_open)
            self.assertEqual(meta["file_length"], len(data))
            self.assertEqual([t["name"] for t in meta["tensors"]],
                             ["a", "b"])  # sorted, order-invariant
            self.assertEqual(sum(t["block_count"] for t in meta["tensors"]),
                             len(meta["blocks"]))
            for blk in meta["blocks"]:
                name = meta["tensors"][blk["tensor_id"]]["name"]
                summ = reader.block_summary(name, blk["index"])
                self.assertEqual(blk["payload_offset"],
                                 summ["payload_offset"])
                self.assertEqual(blk["crc32"], summ["crc32"])
            self.assertEqual(handle.bytes_read, after_open)


if __name__ == "__main__":
    unittest.main()
