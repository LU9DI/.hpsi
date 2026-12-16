"""Pre-gate purpose evidence (NOT a gate approval).

Historical D-15AC definitions were later adopted with changes
(see docs/decisions/2026-12-15-d15ac-adoption-with-changes.md);
this evidence predates that adoption and approves no gate.
This demonstrates end-goal properties that need no gate definition:
per-block summaries from metadata only, mathematical item location,
bounded reads, integrity, and byte-reproducible builds.
"""
import dataclasses
import hashlib
import io
import os
import random
import struct
import subprocess
import sys
import threading
import unittest
import zlib
from pathlib import Path

from hpsi import (ChecksumError, CorruptFileError, HpsiError, HpsiReader,
                  LimitExceededError, Limits, TensorInput,
                  TruncatedFileError, UnsupportedVersionError,
                  WriterInputError,
                  build_container)


class CountingBytesIO(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


def repin(reader):
    # Bytes one end re-pin reads: header+directories+padding
    # (past-EOF probe reads 0 on an unchanged file).
    return (sum(size for _, size in reader._directory_regions)
            + sum(stop - start for start, stop in reader._padding_ranges))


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
            # 1 block payload + its single end re-pin
            self.assertEqual(handle.bytes_read - after_open,
                             64 + repin(reader))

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
            # Spans blocks 0+1 only: 32 payload bytes + 2 re-pins,
            # never block 2 payload.
            self.assertEqual(handle.bytes_read - after_open,
                             32 + 2 * repin(reader))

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
            self.assertEqual(handle.bytes_read - after_open,
                             12 + 2 * repin(reader))  # 2 blocks
            self.assertEqual(reader.read_item("a", (3,)), raw[12:16])
            self.assertEqual(handle.bytes_read - after_open,
                             16 + 3 * repin(reader))  # +short blk

    def test_iter_tensor_blocks_is_lazy_and_incremental(self):
        data, weights = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            it = reader.iter_tensor_blocks("w")
            self.assertEqual(handle.bytes_read, after_open)  # nothing yet
            self.assertEqual(next(it), weights[:64])
            self.assertEqual(handle.bytes_read - after_open,
                             64 + repin(reader))
            self.assertEqual(b"".join(it), weights[64:])
            self.assertEqual(handle.bytes_read - after_open,
                             len(weights) + 16 * repin(reader))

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
            # zero-length read still re-pins (fail closed), no payload
            self.assertEqual(handle.bytes_read - after_open, repin(reader))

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
        # Independent raw parse of docs/hpsi_format.md v0.2: header fields
        # + CRC, directories inside file, first payload 8-aligned, blocks
        # contiguous, every byte header/dir/payload or <8 B zero padding.
        data = build_container(
            [TensorInput("a", (10,), "f32", bytes(range(40))),
             TensorInput("u", (3,), "u8", b"abc")], block_size=16)
        magic, major, minor, flags, hsize, tdir, tlen, bdir, blen, total = \
            struct.unpack_from("<4sHHIIQQQQQ", data, 0)
        crc, reserved = struct.unpack_from("<II", data, 56)
        self.assertEqual((magic, major, minor, flags, hsize),
                         (b"HPSI", 0, 2, 1, 64))
        # Reserved = CRC-32(tensor_dir || block_dir), zero byte growth.
        self.assertEqual(reserved, zlib.crc32(
            data[bdir:bdir + blen],
            zlib.crc32(data[tdir:tdir + tlen])) & 0xFFFFFFFF)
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
                                     overlap * (4 + repin(reader)))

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
        # Newer minor: optional additions may be skipped (defined);
        # directory CRC still verified because flag bit 0 is set.
        with HpsiReader(io.BytesIO(mutated(6, "<H", 3))) as reader:
            self.assertEqual(reader.verify(), 1)
        for offset, fmt, value, err in [
                (4, "<H", 1, UnsupportedVersionError),   # unknown major
                (8, "<I", 2, UnsupportedVersionError),   # unknown flag bit
                (8, "<I", 0, CorruptFileError),    # 0.2 without dir-CRC flag
                (6, "<H", 1, UnsupportedVersionError),   # downgrade to legacy
                (60, "<I", 1, ChecksumError)]:     # wrong directory CRC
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
        # Since format 0.2 (directory CRC-32, proposal A) rejection is
        # always HpsiError and NO flip is silently accepted with changed
        # payload or metadata: the round-5 silent class (65 tensor-dir
        # name/dtype flips) and inert block_id flips are now detected
        # at open; the header CRC also covers the minor byte, so every
        # single-bit flip in the whole file is rejected.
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
                    silent_meta += 1
                else:
                    self.assertEqual(offset, 6, (offset, bit))
                    silent_inert += 1
        self.assertEqual(rejected + silent_meta + silent_inert,
                         len(data) * 8)
        self.assertEqual(silent_meta, 0)     # round-5 class closed, 0.2
        self.assertEqual(silent_inert, 0)    # header CRC covers minor too
        self.assertEqual(rejected, len(data) * 8)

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
        # at every offset. Since 0.2 the directory CRC also covers
        # block_id label bytes, so no non-noop mutation is accepted.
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
        self.assertEqual(accepted, 0)    # directory CRC covers labels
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
        # are self-describing), but since 0.2 reordering changes the
        # directory bytes: rejected at open unless the directory and
        # header CRCs are recomputed, in which case reads are identical.
        tdir, tlen, bdir, blen = struct.unpack_from("<QQQQ", data, 16)
        reordered = bytearray(data)
        a, b = bdir + 4, bdir + 4 + 56
        reordered[a:a + 56] = data[b:b + 56]
        reordered[b:b + 56] = data[a:a + 56]
        with self.assertRaises(ChecksumError):
            self._open_all(reordered)
        struct.pack_into("<I", reordered, 60, zlib.crc32(
            bytes(reordered[bdir:bdir + blen]),
            zlib.crc32(bytes(reordered[tdir:tdir + tlen]))) & 0xFFFFFFFF)
        struct.pack_into("<I", reordered, 56, 0)
        struct.pack_into("<I", reordered, 56,
                         zlib.crc32(bytes(reordered[:64])) & 0xFFFFFFFF)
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

    def test_exhaustive_read_range_oracle_and_exact_bounded_bytes(self):
        # Round 7: every (start, length) pair of a 37 B tensor in 8 B
        # blocks (741 ranges incl. empty/at-end) vs raw-slice oracle;
        # payload bytes read == exactly the overlapping blocks' stored
        # lengths, never a non-overlapping block.
        raw = bytes(range(37))
        data = build_container([TensorInput("a", (37,), "u8", raw)],
                               block_size=8)
        lengths = [8, 8, 8, 8, 5]
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            checked = 0
            for start in range(38):
                for length in range(38 - start):
                    before = handle.bytes_read
                    self.assertEqual(reader.read_range("a", start, length),
                                     raw[start:start + length],
                                     (start, length))
                    want = sum(n for i, n in enumerate(lengths)
                               if length and i * 8 < start + length
                               and (i + 1) * 8 > start)
                    blocks_read = sum(
                        1 for i in range(len(lengths))
                        if length and i * 8 < start + length
                        and (i + 1) * 8 > start)
                    want += repin(reader) * max(blocks_read, 1)
                    self.assertEqual(handle.bytes_read - before, want,
                                     (start, length))
                    checked += 1
            self.assertEqual(checked, 741)
            self.assertGreater(handle.bytes_read, after_open)

    def test_locate_flat_equals_locate_coords_exhaustive_4d(self):
        # Shape (2,3,5,4) i32, block_size=30 (elements straddle):
        # locate_flat and locate(coords) agree for all 120 elements,
        # match independent unravel arithmetic, metadata-only, and
        # read_item returns the exact element bytes.
        raw = struct.pack("<120i", *[i * 7 - 200 for i in range(120)])
        data = build_container([TensorInput("w", (2, 3, 5, 4), "i32", raw)],
                               block_size=30)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for flat in range(120):
                coords, rest = [], flat
                for dim in (4, 5, 3, 2):
                    coords.append(rest % dim)
                    rest //= dim
                coords = tuple(reversed(coords))
                by_flat = reader.locate_flat("w", flat)
                by_coords = reader.locate("w", coords)
                self.assertEqual(by_coords.pop("coords"), list(coords))
                self.assertEqual(by_flat, by_coords)
                self.assertEqual(
                    (by_flat["byte_offset"], by_flat["block_index"],
                     by_flat["offset_in_block"], by_flat["element_bytes"]),
                    (flat * 4, (flat * 4) // 30, (flat * 4) % 30, 4))
                # First element byte sits at payload_offset in raw file.
                self.assertEqual(data[by_flat["payload_offset"]],
                                 raw[flat * 4])
            self.assertEqual(handle.bytes_read, after_open)
            for flat in range(120):
                coords, rest = [], flat
                for dim in (4, 5, 3, 2):
                    coords.append(rest % dim)
                    rest //= dim
                self.assertEqual(
                    reader.read_item("w", tuple(reversed(coords))),
                    raw[flat * 4:flat * 4 + 4])

    def test_seeded_multitensor_property_oracle(self):
        # Deterministic pseudo-random fixture (fixed seed, synthetic):
        # 12 tensors, mixed dtypes/ranks/shapes, block_size=13 so
        # elements straddle. Oracles are independent of the reader:
        # summaries tile, summary CRC == zlib.crc32 of the raw payload
        # slice, payload slice == logical slice (raw codec v0),
        # locate math for every element, exact tensor bytes, shuffled
        # input rebuilds byte-identical.
        rng = random.Random(20261215)
        sizes = {"u8": 1, "i8": 1, "f16": 2, "f32": 4, "i32": 4, "i64": 8}
        inputs = []
        for idx in range(12):
            dtype = rng.choice(sorted(sizes))
            shape = tuple(rng.randint(1, 6)
                          for _ in range(rng.randint(1, 4)))
            count = 1
            for dim in shape:
                count *= dim
            inputs.append(TensorInput(f"t{idx:02d}", shape, dtype,
                                      rng.randbytes(count * sizes[dtype])))
        data = build_container(inputs, block_size=13)
        shuffled = inputs[:]
        rng.shuffle(shuffled)
        self.assertEqual(build_container(shuffled, block_size=13), data)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            total_blocks = 0
            for tensor in inputs:
                size = sizes[tensor.dtype]
                count = len(tensor.data) // size
                nblocks = -(-len(tensor.data) // 13)
                total_blocks += nblocks
                cursor = 0
                for i in range(nblocks):
                    summ = reader.block_summary(tensor.name, i)
                    want_len = min(13, len(tensor.data) - cursor)
                    self.assertEqual(
                        (summ["logical_offset"], summ["logical_length"],
                         summ["stored_length"]),
                        (cursor, want_len, want_len))
                    payload = data[summ["payload_offset"]:
                                   summ["payload_offset"] + want_len]
                    self.assertEqual(payload,
                                     tensor.data[cursor:cursor + want_len])
                    self.assertEqual(int(summ["crc32"], 16),
                                     zlib.crc32(payload) & 0xFFFFFFFF)
                    cursor += want_len
                self.assertEqual(cursor, len(tensor.data))
                for flat in range(count):
                    loc = reader.locate_flat(tensor.name, flat)
                    self.assertEqual(
                        (loc["byte_offset"], loc["block_index"],
                         loc["offset_in_block"]),
                        (flat * size, (flat * size) // 13,
                         (flat * size) % 13))
            self.assertEqual(handle.bytes_read, after_open)  # metadata only
            self.assertEqual(reader.verify(), total_blocks)
            for tensor in reversed(inputs):
                self.assertEqual(reader.read_tensor(tensor.name),
                                 tensor.data)

    def test_interleaved_repeated_reads_idempotent(self):
        # Read order/repetition must not change results (no hidden
        # cursor/cache state): same mixed reads forward, reversed and
        # again, then verify() still passes.
        data, expected = self._two_tensor()
        with HpsiReader(io.BytesIO(data)) as reader:
            def reads():
                return [reader.read_item("weights", (3, 5)),
                        reader.read_range("bias", 5, 11),
                        reader.read_tensor_block("weights", 2),
                        reader.read_tensor("bias"),
                        reader.locate("weights", (7, 7))["payload_offset"]]
            first = reads()
            self.assertEqual(list(reversed(reads())),
                             list(reversed(first)))
            self.assertEqual(reads(), first)
            self.assertEqual(first[3], expected["bias"])
            self.assertEqual(reader.verify(), 5)

    def test_every_truncation_and_extension_rejected(self):
        data, _ = sample()
        for length in range(len(data)):
            with self.assertRaises(HpsiError, msg=str(length)):
                HpsiReader(io.BytesIO(data[:length]))
        for extra in (b"\x00", b"\xff" * 64):
            with self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(data + extra))
    def test_out_of_order_and_subset_block_reassembly(self):
        # Blocks are independently addressable units: fetching every
        # block in a seeded shuffled order and placing it at its
        # summary logical_offset reassembles each tensor byte-exact,
        # reading each payload byte exactly once. Fetching only a
        # subset yields exactly those slices (gaps untouched) and
        # reads only the subset's bytes -- no hidden whole-tensor read.
        rng = random.Random(815)
        raw = {"a": rng.randbytes(101),
               "b": rng.randbytes(140),   # f32 (7,5)
               "c": rng.randbytes(66)}    # f16 (33,)
        data = build_container(
            [TensorInput("a", (101,), "u8", raw["a"]),
             TensorInput("b", (7, 5), "f32", raw["b"]),
             TensorInput("c", (33,), "f16", raw["c"])], block_size=16)
        counts = {n: -(-len(r) // 16) for n, r in raw.items()}
        jobs = [(n, i) for n in raw for i in range(counts[n])]
        rng.shuffle(jobs)
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            out = {n: bytearray(b"\xee" * len(r)) for n, r in raw.items()}
            for name, i in jobs:
                summ = reader.block_summary(name, i)
                block = reader.read_tensor_block(name, i)
                start = summ["logical_offset"]
                self.assertEqual(len(block), summ["logical_length"])
                out[name][start:start + len(block)] = block
            self.assertEqual({n: bytes(v) for n, v in out.items()}, raw)
            self.assertEqual(handle.bytes_read - after_open,
                             sum(len(r) for r in raw.values())
                             + len(jobs) * repin(reader))
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            want_bytes = 0
            for name, r in raw.items():
                out = bytearray(b"\xee" * len(r))
                for i in range(0, counts[name], 2):
                    summ = reader.block_summary(name, i)
                    block = reader.read_tensor_block(name, i)
                    start = summ["logical_offset"]
                    out[start:start + len(block)] = block
                    want_bytes += len(block) + repin(reader)
                    self.assertEqual(block, r[start:start + len(block)])
                for i in range(1, counts[name], 2):
                    start = i * 16
                    self.assertEqual(
                        bytes(out[start:start + min(16, len(r) - start)]),
                        b"\xee" * min(16, len(r) - start))
            self.assertEqual(handle.bytes_read - after_open, want_bytes)
            # subset payload (want minus re-pins) < whole tensors
            self.assertLess(want_bytes - repin(reader) * sum(
                (c + 1) // 2 for c in counts.values()),
                sum(len(r) for r in raw.values()))

    def test_independent_readers_corruption_and_close_isolated(self):
        # Two readers (separate handles, one over a corrupted copy)
        # interleaved: the corrupted one fails verify, the intact one
        # is unaffected before/after, closing one does not affect the
        # other, and payload reads on a closed reader fail closed.
        data, expected = self._two_tensor()
        bad = bytearray(data)
        bad[-1] ^= 0xFF
        good = HpsiReader(io.BytesIO(data))
        broken = HpsiReader(io.BytesIO(bytes(bad)))
        try:
            self.assertEqual(good.read_tensor("bias"), expected["bias"])
            with self.assertRaises(HpsiError):
                broken.verify()
            self.assertEqual(good.verify(), 5)
            self.assertEqual(good.read_tensor("weights"),
                             expected["weights"])
            broken.close()
            self.assertEqual(good.read_item("weights", (7, 7)),
                             expected["weights"][-4:])
        finally:
            broken.close()
            good.close()
        with self.assertRaises(ValueError):
            good.read_tensor("bias")

    def test_logical_view_invariant_across_block_sizes(self):
        # Block size is a storage choice, not a logical one: at
        # block_size 1, 7, 64 and larger-than-tensor, builds are
        # reproducible, tensor/item bytes and locate byte_offset are
        # identical, and block_index/offset follow the size's math.
        weights = struct.pack("<63f", *[i * 0.25 - 8 for i in range(63)])
        vec = bytes(range(53))
        inputs = [TensorInput("w", (9, 7), "f32", weights),
                  TensorInput("v", (53,), "u8", vec)]
        for block_size in (1, 7, 64, 4096):
            data = build_container(inputs, block_size=block_size)
            self.assertEqual(build_container(inputs,
                                             block_size=block_size), data)
            with HpsiReader(io.BytesIO(data)) as reader:
                self.assertEqual(reader.read_tensor("w"), weights)
                self.assertEqual(reader.read_tensor("v"), vec)
                loc = reader.locate("w", (8, 6))  # flat 62, byte 248
                self.assertEqual(
                    (loc["byte_offset"], loc["block_index"],
                     loc["offset_in_block"]),
                    (248, 248 // block_size, 248 % block_size))
                self.assertEqual(reader.read_item("w", (8, 6)),
                                 weights[248:252])
                self.assertEqual(
                    reader.verify(),
                    -(-len(weights) // block_size)
                    + -(-len(vec) // block_size))

    def test_short_read_handle_opens_reads_and_verifies(self):
        # Round 9: BinaryIO.read(n) may return fewer than n bytes
        # (raw/unbuffered handles). verify() already looped; header/
        # directory/block/padding reads must too, instead of
        # misreporting a short read as truncation. A genuine EOF
        # mid-read still fails closed as TruncatedFileError.
        data, expected = self._two_tensor()

        class ShortRead(io.BytesIO):
            def __init__(self, raw, cap=3, budget=None):
                super().__init__(raw)
                self.cap, self.budget = cap, budget

            def read(self, size=-1):
                if self.budget is not None:
                    if self.budget <= 0:
                        return b""
                    size = min(size, self.budget)
                chunk = super().read(min(size, self.cap)
                                     if size >= 0 else self.cap)
                if self.budget is not None:
                    self.budget -= len(chunk)
                return chunk

        for cap in (1, 3, 7):
            with HpsiReader(ShortRead(data, cap=cap)) as reader:
                self.assertEqual(reader.verify(), 5)  # incl. 1 B padding
                self.assertEqual(reader.read_tensor("weights"),
                                 expected["weights"])
                self.assertEqual(reader.read_item("weights", (7, 7)),
                                 expected["weights"][-4:])
                self.assertEqual(reader.read_range("bias", 5, 11),
                                 expected["bias"][5:16])
        # EOF after 100 served bytes: seek/tell still see full length,
        # so this exercises the loop's empty-read exit, not length check.
        with self.assertRaises(TruncatedFileError):
            HpsiReader(ShortRead(data, cap=3, budget=100))

    def test_cross_process_determinism_across_hash_seeds(self):
        # Byte-reproducibility must not depend on process hash
        # randomization or input order: fresh interpreters with
        # PYTHONHASHSEED 0/1/42 build the same shuffled-input
        # container and report the identical SHA-256 as this process.
        code = (
            "import hashlib,struct;"
            "from hpsi import TensorInput,build_container;"
            "w=struct.pack('<64f',*[i*0.5 for i in range(64)]);"
            "b=struct.pack('<8f',*range(8));"
            "d=build_container([TensorInput('weights',(8,8),'f32',w),"
            "TensorInput('bias',(8,),'f32',b)],block_size=64);"
            "print(hashlib.sha256(d).hexdigest())")
        data, _ = self._two_tensor()
        want = hashlib.sha256(data).hexdigest()
        root = Path(__file__).resolve().parent.parent
        for seed in ("0", "1", "42"):
            env = {**os.environ, "PYTHONHASHSEED": seed}
            out = subprocess.run([sys.executable, "-c", code], cwd=root,
                                 env=env, capture_output=True, text=True,
                                 timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertEqual(out.stdout.strip(), want, seed)

    def test_threaded_independent_readers_exact(self):
        # Runtime use: concurrent readers, each on its own handle over
        # the same bytes, interleaving verify/item/range/block reads
        # must all return byte-exact results (no shared cursor state).
        data, expected = self._two_tensor()
        errors = []

        def work(n):
            try:
                with HpsiReader(io.BytesIO(data)) as reader:
                    for i in range(20):
                        self.assertEqual(reader.verify(), 5)
                        self.assertEqual(
                            reader.read_item("weights", (n, i % 8)),
                            expected["weights"][(n * 8 + i % 8) * 4:
                                                (n * 8 + i % 8) * 4 + 4])
                        self.assertEqual(reader.read_range("bias", 4, 12),
                                         expected["bias"][4:16])
            except BaseException as exc:  # collected, asserted below
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(n,))
                   for n in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])

    def test_non_int_indices_fail_closed_every_entry_point(self):
        # Round 10: bool/float alias int dict keys (True == 1 == 1.0).
        # read_tensor_block/locate_flat/read_range already rejected
        # them; read_block/block_summary silently served block 1.
        # Every public entry point must fail closed, reading 0 payload
        # bytes, and valid access must stay byte-exact afterwards.
        data, expected = self._two_tensor()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            bad = (True, 1.0, "1", None)
            calls = []
            for value in bad:
                calls += [
                    lambda v=value: reader.read_block(v),
                    lambda v=value: reader.block_summary("weights", v),
                    lambda v=value: reader.read_tensor_block("weights", v),
                    lambda v=value: reader.locate_flat("weights", v),
                    lambda v=value: reader.locate("weights", (v, 0)),
                    lambda v=value: reader.read_item("weights", (0, v)),
                    lambda v=value: reader.read_range("bias", v, 4),
                    lambda v=value: reader.read_range("bias", 0, v),
                ]
            for call in calls:
                with self.assertRaises(KeyError):
                    call()
            self.assertEqual(handle.bytes_read, after_open)
            self.assertEqual(reader.read_block(1),
                             expected["weights"][:64])
            self.assertEqual(
                reader.block_summary("weights", 1)["block_index"], 1)
            self.assertEqual(reader.verify(), 5)

    def test_limits_exact_boundary_accepted_one_less_rejected(self):
        # Allocation caps (FR-009) are inclusive: a container exactly
        # at each cap opens/verifies; one unit below the true value
        # rejects before payload trust. Values from the fixture:
        # 728 B file, 2 tensors, 5 blocks, dirs 91/284 B, max block
        # 64 B, longest name 7 B, rank 2, dimension 8, tensor 256 B.
        data, _ = self._two_tensor()
        exact = [dict(max_file_bytes=len(data)), dict(max_tensors=2),
                 dict(max_blocks=5), dict(max_directory_bytes=284),
                 dict(max_block_bytes=64), dict(max_name_bytes=7),
                 dict(max_rank=2), dict(max_dimension=8),
                 dict(max_tensor_bytes=256)]
        for kw in exact:
            with HpsiReader(io.BytesIO(data),
                            limits=Limits(**kw)) as reader:
                self.assertEqual(reader.verify(), 5, kw)
        under = [dict(max_file_bytes=len(data) - 1),
                 dict(max_tensors=1), dict(max_blocks=4),
                 dict(max_directory_bytes=283),
                 dict(max_block_bytes=63), dict(max_name_bytes=6),
                 dict(max_rank=1), dict(max_tensor_bytes=255)]
        for kw in under:
            with self.assertRaises(LimitExceededError, msg=str(kw)):
                HpsiReader(io.BytesIO(data), limits=Limits(**kw))
        # Dimension cap surfaces as CorruptFileError (shape validator),
        # still fail-closed HpsiError; pinned, not silently accepted.
        with self.assertRaises(HpsiError):
            HpsiReader(io.BytesIO(data), limits=Limits(max_dimension=7))

    def test_returned_structures_and_input_snapshot_isolated(self):
        # Mutating anything handed out (metadata/summary/locate dicts)
        # or the writer's input buffer afterwards must not poison the
        # reader or the built container; descriptors are frozen.
        raw = bytearray(struct.pack("<64f", *range(64)))
        bias = struct.pack("<8f", *range(8))
        data = build_container(
            [TensorInput("weights", (8, 8), "f32", raw),
             TensorInput("bias", (8,), "f32", bias)], block_size=64)
        raw[:] = b"\xff" * len(raw)  # snapshot, not a live view
        with HpsiReader(io.BytesIO(data)) as reader:
            meta = reader.metadata()
            meta["tensors"][0]["name"] = "hacked"
            meta["blocks"].clear()
            summ = reader.block_summary("weights", 0)
            summ["logical_offset"] = 999
            loc = reader.locate("weights", (1, 2))
            loc["coords"].append(9)
            loc["payload_offset"] = 0
            with self.assertRaises(dataclasses.FrozenInstanceError):
                reader.tensors[0].name = "hacked"
            with self.assertRaises(dataclasses.FrozenInstanceError):
                reader.blocks[0].crc32 = 0
            self.assertEqual(
                [t["name"] for t in reader.metadata()["tensors"]],
                ["bias", "weights"])  # sorted; mutation did not stick
            self.assertEqual(len(reader.metadata()["blocks"]), 5)
            self.assertEqual(
                reader.block_summary("weights", 0)["logical_offset"], 0)
            self.assertEqual(reader.locate("weights", (1, 2))["coords"],
                             [1, 2])
            self.assertEqual(reader.read_tensor("weights"),
                             struct.pack("<64f", *range(64)))
            self.assertEqual(reader.verify(), 5)

    def test_post_open_mutation_truncation_extension(self):
        # The reader parses header/directories once at open and checks
        # payload CRC on every read: external mutation/truncation after
        # open must fail closed per affected block, never serve altered
        # bytes silently. Extension past the parsed length is inert.
        weights = struct.pack("<4f", 1, 2, 3, 4)
        data = build_container(
            [TensorInput("w", (4,), "f32", weights)], block_size=8)
        payload = HpsiReader(io.BytesIO(data)).blocks[0].payload_offset

        handle = io.BytesIO(data)
        reader = HpsiReader(handle)
        handle.seek(payload)
        handle.write(b"\xff")  # corrupt block 0 after open
        with self.assertRaises(ChecksumError):
            reader.read_block(0)
        with self.assertRaises(ChecksumError):
            reader.read_tensor("w")
        with self.assertRaises(ChecksumError):
            reader.read_item("w", (0,))
        with self.assertRaises(ChecksumError):
            reader.verify()
        # Unaffected block/element stay byte-exact (isolation).
        self.assertEqual(reader.read_block(1), weights[8:])
        self.assertEqual(reader.read_item("w", (3,)), weights[12:])

        handle = io.BytesIO(data)
        reader = HpsiReader(handle)
        handle.truncate(payload + 6)  # truncate inside block 0
        with self.assertRaises(TruncatedFileError):
            reader.read_block(0)
        with self.assertRaises(TruncatedFileError):
            reader.read_block(1)
        with self.assertRaises(TruncatedFileError):
            reader.verify()

        handle = io.BytesIO(data)
        reader = HpsiReader(handle)
        handle.seek(0, io.SEEK_END)
        handle.write(b"XXXX")  # extension after open: fail closed
        with self.assertRaises(CorruptFileError):
            reader.verify()
        with self.assertRaises(CorruptFileError):
            reader.read_tensor("w")

        # Directory bytes mutated after open are re-detected by
        # verify()'s directory-digest re-pin; reopening the mutated
        # bytes is also rejected by the 0.2 directory CRC.
        mutated = bytearray(data)
        mutated[100] ^= 0xFF
        handle = io.BytesIO(data)
        reader = HpsiReader(handle)
        handle.seek(100)
        handle.write(bytes([mutated[100]]))
        with self.assertRaises(CorruptFileError):
            reader.verify()
        with self.assertRaises(HpsiError):
            HpsiReader(io.BytesIO(bytes(mutated)))

    def test_writer_shape_name_contract_and_strided_memoryview(self):
        # Out-of-contract shapes/names reject at write time (no partial
        # container); a strided memoryview is snapshotted by value.
        for bad in (TensorInput("s", (), "f32", struct.pack("<f", 1)),
                    TensorInput("e", (0,), "f32", b""),
                    TensorInput("ção", (1,), "u8", b"\x01"),
                    TensorInput("b", (True,), "u8", b"\x01"),
                    TensorInput("f", (1.0,), "u8", b"\x01")):
            with self.assertRaises(WriterInputError):
                build_container([bad], block_size=8)
        backing = bytearray(b"\x01\x02\x03\x04")
        data = build_container(
            [TensorInput("m", (2,), "u8", memoryview(backing)[::2])],
            block_size=8)
        backing[:] = b"\xff" * 4  # snapshot, not a live view
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.read_tensor("m"), b"\x01\x03")
            self.assertEqual(reader.verify(), 1)

    def test_coords_matrix_and_context_manager_close_on_exception(self):
        weights = struct.pack("<4f", 1, 2, 3, 4)
        data = build_container(
            [TensorInput("w", (4,), "f32", weights)], block_size=8)
        handle = io.BytesIO(data)
        with self.assertRaises(RuntimeError):
            with HpsiReader(handle) as reader:
                for bad in ((True,), (1.0,), ("1",), (1, 2), (), (4,),
                            (-1,)):
                    with self.assertRaises(KeyError):
                        reader.locate("w", bad)
                    with self.assertRaises(KeyError):
                        reader.read_item("w", bad)
                self.assertEqual(reader.read_item("w", [1]),
                                 weights[4:8])  # list coords accepted
                raise RuntimeError("boom")
        self.assertTrue(handle.closed)  # closed even on exception

    def test_use_after_close_fail_closed_directory_pinned(self):
        # Double close is harmless; payload entry points fail closed
        # (ValueError from the closed handle, never silent bytes).
        # Directory-only views keep serving the parsed metadata after
        # close: pinned contract, they touch no payload byte.
        data, _ = sample()
        handle = CountingBytesIO(data)
        reader = HpsiReader(handle)
        reader.close()
        reader.close()
        self.assertTrue(handle.closed)
        for fn in (lambda: reader.read_block(0),
                   lambda: reader.read_tensor("w"),
                   lambda: reader.read_item("w", (0, 0)),
                   lambda: reader.verify()):
            with self.assertRaises(ValueError):
                fn()
        self.assertEqual(reader.locate("w", (15, 15))["flat_index"], 255)
        self.assertEqual(reader.block_summary("w", 0)["logical_offset"], 0)
        self.assertEqual(reader.metadata()["format"], "0.2")
        with self.assertRaises(ValueError):
            reader.read_range("w", 0, 0)  # zero-length re-pins too

    def test_writer_input_matrix_and_empty_container(self):
        good = TensorInput("a", (1,), "f32", b"1234")
        for bad_size in (0, -1, True, 64.0, 67108865):
            with self.assertRaises(WriterInputError):
                build_container([good], block_size=bad_size)
        for bad in ([good, TensorInput("a", (1,), "f32", b"5678")],
                    [TensorInput("", (1,), "f32", b"1234")],
                    [TensorInput("a", (2,), "f32", b"1234")],
                    [TensorInput("a", (1,), "f99", b"1234")]):
            with self.assertRaises(WriterInputError):
                build_container(bad, block_size=64)
        # Empty tensor list: valid, reproducible, verifies 0 blocks.
        empty = build_container([], block_size=64)
        self.assertEqual(empty, build_container([], block_size=64))
        with HpsiReader(io.BytesIO(empty)) as reader:
            self.assertEqual(reader.verify(), 0)
            self.assertEqual(reader.metadata()["tensors"], [])
            with self.assertRaises(KeyError):
                reader.tensor("a")

    def test_nonzero_alignment_padding_rejected_by_verify(self):
        # Padding is hidden-data surface: flipping the byte just
        # before the first payload (alignment padding in this
        # fixture) opens (padding is not read at open), but
        # read_tensor()/verify() reject it via the re-pin.
        raw = struct.pack("<10f", *range(10))
        data = build_container(
            [TensorInput("a", (10,), "f32", raw)], block_size=16)
        with HpsiReader(io.BytesIO(data)) as reader:
            payload = reader.block_summary("a", 0)["payload_offset"]
        self.assertEqual(data[payload - 1], 0)  # padding precondition
        bad = bytearray(data)
        bad[payload - 1] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(bad))) as reader:
            with self.assertRaises(CorruptFileError):
                reader.read_tensor("a")
            with self.assertRaises(CorruptFileError):
                reader.verify()

    def test_name_boundary_charset_and_case_prefix_distinct(self):
        # Name contract exact boundary: 128 chars accepted and read
        # back byte-exact, 129 rejected; path/space/NUL/dot names
        # reject at write time. Case and prefix variants are distinct
        # tensors (no folding, no prefix matching).
        long_name = "a" * 128
        data = build_container(
            [TensorInput(long_name, (1,), "u8", b"\x07"),
             TensorInput("W", (1,), "u8", b"\x01"),
             TensorInput("w", (1,), "u8", b"\x02"),
             TensorInput("w2", (1,), "u8", b"\x03")], block_size=8)
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.read_tensor(long_name), b"\x07")
            self.assertEqual(
                [reader.read_tensor(n) for n in ("W", "w", "w2")],
                [b"\x01", b"\x02", b"\x03"])
            self.assertEqual(reader.verify(), 4)
        for bad in ("a" * 129, "a/b", "a b", "a\x00b", ".", "..",
                    "evil\n"):
            with self.assertRaises(WriterInputError):
                build_container(
                    [TensorInput(bad, (1,), "u8", b"\x01")],
                    block_size=8)

    def test_unknown_name_every_entry_point_no_payload_read(self):
        # Every name-taking entry point fails closed with KeyError for
        # an unknown tensor, and none touches a payload byte doing so.
        data, _ = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for fn in (lambda: reader.tensor("nope"),
                       lambda: reader.read_tensor("nope"),
                       lambda: reader.read_tensor_block("nope", 0),
                       lambda: list(reader.iter_tensor_blocks("nope")),
                       lambda: reader.locate("nope", (0, 0)),
                       lambda: reader.locate_flat("nope", 0),
                       lambda: reader.read_range("nope", 0, 1),
                       lambda: reader.read_item("nope", (0, 0)),
                       lambda: reader.block_summary("nope", 0)):
                with self.assertRaises(KeyError):
                    fn()
            self.assertEqual(handle.bytes_read, after_open)

    def test_iter_partial_then_close_and_verify_idempotent(self):
        # A partially consumed block iterator fails closed after
        # close (never silent/truncated bytes); verify() is
        # idempotent and does not disturb subsequent exact reads.
        raw = struct.pack("<16f", *range(16))
        data = build_container(
            [TensorInput("w", (16,), "f32", raw)], block_size=16)
        reader = HpsiReader(io.BytesIO(data))
        blocks = reader.iter_tensor_blocks("w")
        self.assertEqual(next(blocks), raw[:16])
        reader.close()
        with self.assertRaises(ValueError):
            next(blocks)
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.verify(), 4)
            self.assertEqual(reader.verify(), 4)
            self.assertEqual(reader.read_tensor("w"), raw)

    def test_directory_immutable_verify_cannot_be_neutered(self):
        # Regression: tensors/blocks were public lists, so clear()
        # made verify() return 0 on a corrupt file (false assurance)
        # and metadata() report an empty directory. Now tuples.
        data, _ = sample()
        bad = bytearray(data)
        bad[-1] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(bad))) as reader:
            self.assertIsInstance(reader.tensors, tuple)
            self.assertIsInstance(reader.blocks, tuple)
            with self.assertRaises(AttributeError):
                reader.blocks.clear()  # type: ignore[attr-defined]
            with self.assertRaises(TypeError):
                reader.tensors[0] = reader.tensors[0]  # type: ignore[index]
            with self.assertRaises(ChecksumError):
                reader.verify()  # still sees every block
            self.assertEqual(
                [t["name"] for t in reader.metadata()["tensors"]], ["w"])
            self.assertEqual(len(reader.metadata()["blocks"]),
                             len(reader.blocks))

    def test_malformed_name_and_coords_fail_closed_no_payload(self):
        # Non-str/unhashable names and non-sequence coords used to
        # leak TypeError; now KeyError like unknown names, with zero
        # payload bytes read.
        data, _ = sample()
        handle = CountingBytesIO(data)
        with HpsiReader(handle) as reader:
            after_open = handle.bytes_read
            for bad_name in (["w"], {"w": 1}, b"w", 1, None, True):
                with self.assertRaises(KeyError):
                    reader.tensor(bad_name)  # type: ignore[arg-type]
                with self.assertRaises(KeyError):
                    reader.read_tensor(bad_name)  # type: ignore[arg-type]
            for bad_coords in (None, 1, "ab", b"ab", {0: 0}):
                with self.assertRaises(KeyError):
                    reader.locate("w", bad_coords)  # type: ignore[arg-type]
                with self.assertRaises(KeyError):
                    reader.read_item("w", bad_coords)  # type: ignore[arg-type]
            self.assertEqual(handle.bytes_read, after_open)
            # List coords remain accepted (sequence contract).
            self.assertEqual(reader.locate("w", [1, 2])["coords"], [1, 2])

    def test_limits_and_shape_type_matrix_fail_closed(self):
        # Duck-typed/bool/float/zero caps must not silently disable
        # allocation limits on either side; scalar/zero-dim and
        # non-int dims are outside the writer contract.
        for kwargs in ({"max_tensors": True}, {"max_tensors": 1.5},
                       {"max_tensors": 0}, {"max_rank": -1}):
            with self.assertRaises(ValueError):
                Limits(**kwargs)
        data, _ = sample()
        with self.assertRaises(TypeError):
            HpsiReader(io.BytesIO(data), limits=object())  # type: ignore[arg-type]
        good = TensorInput("a", (1,), "u8", b"x")
        with self.assertRaises(WriterInputError):
            build_container([good], limits=object())  # type: ignore[arg-type]
        for shape, payload in (((), b"1234"), ((0,), b""),
                               ((3, 0), b""), ((True,), b"x"),
                               ((2.0,), b"xy"), (("2",), b"xy")):
            with self.assertRaises(WriterInputError):
                build_container(
                    [TensorInput("a", shape, "u8", payload)],  # type: ignore[arg-type]
                    block_size=8)
        for bad_data in ("x", 1, None):
            with self.assertRaises(WriterInputError):
                build_container(
                    [TensorInput("a", (1,), "u8", bad_data)],  # type: ignore[arg-type]
                    block_size=8)


if __name__ == "__main__":
    unittest.main()
