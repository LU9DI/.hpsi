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
import zlib

from hpsi import (ChecksumError, CorruptFileError, HpsiError, HpsiReader,
                  TensorInput, UnsupportedVersionError, WriterInputError,
                  build_container)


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

    def test_raw_header_and_byte_accounting_oracle(self):
        # Independent raw parse of docs/hpsi_format.md v0.1: header fields
        # + CRC, directories inside file, first payload 8-aligned, blocks
        # contiguous, every byte header/dir/payload or <8 B zero padding.
        data = build_container(
            [TensorInput("a", (10,), "f32", bytes(range(40))),
             TensorInput("u", (3,), "u8", b"abc")], block_size=16)
        magic, major, minor, flags, hsize, tdir, tlen, bdir, blen, total = \
            struct.unpack_from("<4sHHIIQQQQQ", data, 0)
        crc, reserved = struct.unpack_from("<II", data, 56)
        self.assertEqual((magic, major, minor, flags, hsize, reserved),
                         (b"HPSI", 0, 1, 0, 64, 0))
        self.assertEqual(total, len(data))
        hdr = bytearray(data[:64]); struct.pack_into("<I", hdr, 56, 0)
        self.assertEqual(crc, zlib.crc32(bytes(hdr)) & 0xFFFFFFFF)
        with HpsiReader(io.BytesIO(data)) as reader:
            blocks = reader.metadata()["blocks"]
        intervals = sorted([(0, 64), (tdir, tdir + tlen),
                            (bdir, bdir + blen)] +
                           [(b["payload_offset"],
                             b["payload_offset"] + b["stored_length"])
                            for b in blocks])
        self.assertEqual(blocks[0]["payload_offset"] % 8, 0)
        for prev, cur in zip(blocks, blocks[1:]):  # contiguous payloads
            self.assertEqual(cur["payload_offset"],
                             prev["payload_offset"] + prev["stored_length"])
        cursor = 0
        for start, stop in intervals:
            self.assertGreaterEqual(start, cursor)  # no overlap
            self.assertLess(start - cursor, 8)      # padding only
            self.assertEqual(data[cursor:start], bytes(start - cursor))
            cursor = stop
        self.assertEqual(cursor, len(data))         # nothing unaccounted

    def test_all_dtypes_locate_and_bounded_read(self):
        cases = [("u8", "<3B", (1, 2, 3)), ("i8", "<3b", (-1, 0, 1)),
                 ("f16", "<3e", (1.5, -2.5, 0.25)),
                 ("f32", "<3f", (1.0, 2.0, 3.0)),
                 ("i32", "<3i", (-5, 0, 5)), ("i64", "<3q", (-9, 0, 9))]
        for dtype, fmt, vals in cases:
            raw = struct.pack(fmt, *vals); size = len(raw) // 3
            data = build_container([TensorInput("t", (3,), dtype, raw)],
                                   block_size=4)
            handle = CountingBytesIO(data)
            with HpsiReader(handle) as reader:
                after_open = handle.bytes_read
                loc = reader.locate("t", (2,))
                self.assertEqual((loc["byte_offset"], loc["element_bytes"],
                                  loc["block_index"], loc["offset_in_block"]),
                                 (2 * size, size, (2 * size) // 4,
                                  (2 * size) % 4), dtype)
                self.assertEqual(handle.bytes_read, after_open)
                self.assertEqual(reader.read_item("t", (2,)), raw[2*size:])
                # only blocks overlapping the element (i64 straddles two 4 B blocks)
                overlap = (2*size + size - 1)//4 - (2*size)//4 + 1
                self.assertLessEqual(handle.bytes_read - after_open,
                                     4 * overlap)

    def test_versioning_contract_fail_closed(self):
        base = build_container(
            [TensorInput("w", (4,), "f32", struct.pack("<4f", 1, 2, 3, 4))],
            block_size=16)
        def mutated(offset, fmt, value):
            b = bytearray(base); struct.pack_into(fmt, b, offset, value)
            struct.pack_into("<I", b, 56, 0)
            struct.pack_into("<I", b, 56,
                             zlib.crc32(bytes(b[:64])) & 0xFFFFFFFF)
            return bytes(b)
        # Newer minor: optional additions may be skipped (defined).
        with HpsiReader(io.BytesIO(mutated(6, "<H", 2))) as reader:
            self.assertEqual(reader.verify(), 1)
        for offset, fmt, value, err in [
                (4, "<H", 1, UnsupportedVersionError),   # unknown major
                (8, "<I", 1, UnsupportedVersionError),   # unknown flags
                (60, "<I", 1, CorruptFileError)]:        # reserved != 0
            with self.assertRaises(err):
                HpsiReader(io.BytesIO(mutated(offset, fmt, value)))

    def test_writer_rejects_out_of_contract_shapes(self):
        for shape, dtype, raw in [((), "f32", b"1234"),
                                  ((0,), "f32", b""),
                                  ((2,) * 9, "u8", bytes(512)),
                                  ((3,), "f32", b"1234"),      # byte mismatch
                                  ((3,), "f64", bytes(24))]:   # unknown dtype
            with self.assertRaises(WriterInputError, msg=str((shape, dtype))):
                build_container([TensorInput("t", shape, dtype, raw)],
                                block_size=16)

    def test_single_bit_corruption_sweep_no_silent_payload(self):
        # Exhaustive: every single-bit flip in a 2-tensor container.
        # Guaranteed today: rejection is always HpsiError, and an accepted
        # container never yields silently-wrong payload bytes. Pinned
        # known limitation (decision doc round 5): tensor-directory
        # name/dtype bytes have no CRC, so flips there can silently
        # rename/reinterpret (same-size dtype); block_id is an inert
        # unique label. Any NEW silent class fails this test.
        weights = struct.pack("<64f", *[i * 0.5 for i in range(64)])
        bias = struct.pack("<8f", *range(8))
        data = build_container(
            [TensorInput("weights", (8, 8), "f32", weights),
             TensorInput("bias", (8,), "f32", bias)], block_size=64)
        expected = {"weights": ("f32", (8, 8), weights),
                    "bias": ("f32", (8,), bias)}
        # Raw-parse offsets of name/dtype/block_id bytes (format doc).
        tdir, tlen, bdir = struct.unpack_from("<QQQ", data, 16)[0], \
            struct.unpack_from("<Q", data, 24)[0], \
            struct.unpack_from("<Q", data, 32)[0]
        name_dtype, pos = set(), tdir + 4
        for _ in range(struct.unpack_from("<I", data, tdir)[0]):
            name_len, rank = struct.unpack_from("<HB", data, pos + 4)
            name_dtype.add(pos + 7)                      # dtype byte
            name_dtype.update(range(pos + 10, pos + 10 + name_len))
            pos += 10 + name_len + rank * 8 + 8 + 4 + 4
        block_ids = set()
        for i in range(struct.unpack_from("<I", data, bdir)[0]):
            start = bdir + 4 + i * 56
            block_ids.update(range(start, start + 4))
        silent_meta = silent_inert = rejected = 0
        for offset in range(len(data)):
            for bit in range(8):
                mutated = bytearray(data)
                mutated[offset] ^= 1 << bit
                try:
                    with HpsiReader(io.BytesIO(bytes(mutated))) as reader:
                        reader.verify()
                        got = {t["name"]: (t["dtype"], tuple(t["shape"]),
                                           reader.read_tensor(t["name"]))
                               for t in reader.metadata()["tensors"]}
                except HpsiError:
                    rejected += 1
                    continue
                # Payload bytes are never silently wrong.
                self.assertEqual(sorted(v[2] for v in got.values()),
                                 sorted(v[2] for v in expected.values()),
                                 (offset, bit))
                if got != expected:
                    self.assertIn(offset, name_dtype, (offset, bit, got))
                    silent_meta += 1
                elif offset not in block_ids:
                    # Only other accepted-identical flips: newer-minor
                    # version byte (defined optional-addition skip).
                    self.assertEqual(offset, 6, (offset, bit))
                    silent_inert += 1
                else:
                    silent_inert += 1
        self.assertEqual(rejected + silent_meta + silent_inert,
                         len(data) * 8)
        self.assertGreater(silent_meta, 0)   # pinned limitation, round 5
        self.assertGreater(rejected, len(data) * 8 * 0.95)

    def _two_tensor(self):
        weights = struct.pack("<64f", *[i * 0.5 for i in range(64)])
        bias = struct.pack("<8f", *range(8))
        data = build_container(
            [TensorInput("weights", (8, 8), "f32", weights),
             TensorInput("bias", (8,), "f32", bias)], block_size=64)
        return data, {"weights": weights, "bias": bias}

    def _open_all(self, mutated):
        with HpsiReader(io.BytesIO(bytes(mutated))) as reader:
            reader.verify()
            return {t["name"]: reader.read_tensor(t["name"])
                    for t in reader.metadata()["tensors"]}

    def test_byte_and_burst_corruption_no_silent_anything(self):
        # Round 6, beyond round 5 single-bit: every byte XORed with
        # 0xFF / set to 0xFF / zeroed, plus zero-bursts of 4/8/16/64 B
        # at every offset. Stronger corruption closes the round-5
        # silent class (name/dtype flips become invalid, not renamed/
        # reinterpreted): the only accepted mutations are inert
        # block_id label bytes yielding byte-identical tensors.
        data, expected = self._two_tensor()
        bdir = struct.unpack_from("<Q", data, 32)[0]
        block_ids = set()
        for i in range(struct.unpack_from("<I", data, bdir)[0]):
            block_ids.update(range(bdir + 4 + i * 56, bdir + 8 + i * 56))
        accepted = rejected = noop = 0
        for offset in range(len(data)):
            for value in (data[offset] ^ 0xFF, 0xFF, 0x00):
                if value == data[offset]:
                    noop += 1
                    continue
                mutated = bytearray(data)
                mutated[offset] = value
                try:
                    got = self._open_all(mutated)
                except HpsiError:
                    rejected += 1
                    continue
                self.assertIn(offset, block_ids, (offset, value))
                self.assertEqual(got, expected, (offset, value))
                accepted += 1
        for width in (4, 8, 16, 64):
            for offset in range(len(data) - width + 1):
                mutated = bytearray(data)
                mutated[offset:offset + width] = b"\x00" * width
                if bytes(mutated) == data:
                    noop += 1
                    continue
                with self.assertRaises(HpsiError, msg=(width, offset)):
                    self._open_all(mutated)
                rejected += 1
        self.assertGreater(accepted, 0)  # inert labels only, pinned
        self.assertGreater(rejected, 4000)

    def test_block_payload_swap_duplication_detected_dir_order_inert(self):
        data, expected = self._two_tensor()
        with HpsiReader(io.BytesIO(data)) as reader:
            off = [reader.block_summary("weights", i)["payload_offset"]
                   for i in range(4)]
            bias_off = reader.block_summary("bias", 0)["payload_offset"]
        cases = []
        swapped = bytearray(data)  # equal-size blocks, same tensor
        swapped[off[0]:off[0] + 64] = data[off[1]:off[1] + 64]
        swapped[off[1]:off[1] + 64] = data[off[0]:off[0] + 64]
        cases.append(swapped)
        crossed = bytearray(data)  # cross-tensor prefix swap
        crossed[off[0]:off[0] + 32] = data[bias_off:bias_off + 32]
        crossed[bias_off:bias_off + 32] = data[off[0]:off[0] + 32]
        cases.append(crossed)
        duplicated = bytearray(data)  # one block overwrites another
        duplicated[off[1]:off[1] + 64] = data[off[0]:off[0] + 64]
        cases.append(duplicated)
        for mutated in cases:
            with HpsiReader(io.BytesIO(bytes(mutated))) as reader:
                with self.assertRaises(ChecksumError):
                    reader.verify()
        # Isolation under swap: untouched tensor/blocks stay exact.
        with HpsiReader(io.BytesIO(bytes(swapped))) as reader:
            self.assertEqual(reader.read_tensor("bias"), expected["bias"])
            self.assertEqual(reader.read_tensor_block("weights", 2),
                             expected["weights"][128:192])
        # Block-directory entry order is semantically inert (entries
        # are self-describing): reordering verifies and reads identically.
        bdir = struct.unpack_from("<Q", data, 32)[0]
        reordered = bytearray(data)
        a, b = bdir + 4, bdir + 4 + 56
        reordered[a:a + 56] = data[b:b + 56]
        reordered[b:b + 56] = data[a:a + 56]
        self.assertEqual(self._open_all(reordered), expected)

    def test_corruption_isolated_per_block_matrix(self):
        # Corrupt each block's payload in turn: exactly that block
        # fails (ChecksumError), every other block of every tensor
        # stays readable and byte-exact, and verify() fails closed.
        data, expected = self._two_tensor()
        blocks = [("weights", i) for i in range(4)] + [("bias", 0)]
        with HpsiReader(io.BytesIO(data)) as reader:
            summaries = {key: reader.block_summary(*key) for key in blocks}
        for victim in blocks:
            mutated = bytearray(data)
            mutated[summaries[victim]["payload_offset"]] ^= 0xFF
            with HpsiReader(io.BytesIO(bytes(mutated))) as reader:
                for key in blocks:
                    s = summaries[key]
                    want = expected[key[0]][s["logical_offset"]:
                                            s["logical_offset"]
                                            + s["logical_length"]]
                    if key == victim:
                        with self.assertRaises(ChecksumError, msg=str(key)):
                            reader.read_tensor_block(*key)
                    else:
                        self.assertEqual(reader.read_tensor_block(*key),
                                         want, (victim, key))
                with self.assertRaises(ChecksumError):
                    reader.verify()

    def test_every_truncation_and_extension_rejected(self):
        data, _ = sample()
        for length in range(len(data)):
            with self.assertRaises(HpsiError, msg=str(length)):
                HpsiReader(io.BytesIO(data[:length]))
        for extra in (b"\x00", b"\xff" * 64):
            with self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(data + extra))


if __name__ == "__main__":
    unittest.main()
