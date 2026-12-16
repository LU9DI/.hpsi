"""Format 0.2 directory CRC-32 (proposal A).

Pre-registered in docs/decisions/2026-12-15-directory-crc-preregistration.md.
Writer emits minor 2 + flag bit 0 + reserved=CRC-32(tensor_dir ||
block_dir), zero byte growth; pre-0.2 readers fail closed on the
flag/reserved; new reader verifies at open and still reads legacy
0.1 containers. CRC-32 is corruption detection, not authenticity.
"""
import io
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from hpsi import (ChecksumError, CorruptFileError, HpsiReader,
                  TensorInput, UnsupportedVersionError, build_container,
                  write_container)


def sample():
    weights = struct.pack("<64f", *[i * 0.5 for i in range(64)])
    bias = struct.pack("<8f", *range(8))
    data = build_container(
        [TensorInput("weights", (8, 8), "f32", weights),
         TensorInput("bias", (8,), "f32", bias)], block_size=64)
    return data, {"weights": weights, "bias": bias}


def fix_header_crc(b):
    struct.pack_into("<I", b, 56, 0)
    struct.pack_into("<I", b, 56, zlib.crc32(bytes(b[:64])) & 0xFFFFFFFF)
    return bytes(b)


def legacy(data):
    """Exact pre-0.2 bytes for the same layout: minor 1, flag 0, rsvd 0."""
    b = bytearray(data)
    struct.pack_into("<H", b, 6, 1)
    struct.pack_into("<I", b, 8, 0)
    struct.pack_into("<I", b, 60, 0)
    return fix_header_crc(b)


class CountingBytesIO(io.BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.bytes_read = 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


class DirectoryCrcTests(unittest.TestCase):
    def test_writer_emits_02_zero_growth_streaming_identical(self):
        data, expected = sample()
        old = legacy(data)
        self.assertEqual(len(data), len(old))          # zero byte growth
        # Only header bytes 6..11 (minor/flags), 56..63 (CRCs) differ.
        diff = {i for i in range(len(data)) if data[i] != old[i]}
        self.assertTrue(diff <= set(range(6, 12)) | set(range(56, 64)), diff)
        magic, major, minor, flags = struct.unpack_from("<4sHHI", data, 0)
        self.assertEqual((magic, major, minor, flags), (b"HPSI", 0, 2, 1))
        tdir, tlen, bdir, blen = struct.unpack_from("<QQQQ", data, 16)
        self.assertEqual(
            struct.unpack_from("<I", data, 60)[0],
            zlib.crc32(data[bdir:bdir + blen],
                       zlib.crc32(data[tdir:tdir + tlen])) & 0xFFFFFFFF)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", [
                TensorInput("weights", (8, 8), "f32", expected["weights"]),
                TensorInput("bias", (8,), "f32", expected["bias"])],
                block_size=64)
            self.assertEqual(path.read_bytes(), data)  # streaming == buffer
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.metadata()["format"], "0.2")
            self.assertEqual(reader.verify(), 5)
            for name, raw in expected.items():
                self.assertEqual(reader.read_tensor(name), raw)

    def test_empty_container(self):
        data = build_container([])
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.verify(), 0)
            self.assertEqual(reader.metadata()["tensors"], [])

    def test_legacy_01_still_readable(self):
        data, expected = sample()
        with HpsiReader(io.BytesIO(legacy(data))) as reader:
            self.assertEqual(reader.metadata()["format"], "0.1")
            self.assertEqual(reader.verify(), 5)
            for name, raw in expected.items():
                self.assertEqual(reader.read_tensor(name), raw)

    def test_old_reader_would_fail_closed(self):
        # Pre-0.2 reader rules: flags != 0 -> UnsupportedVersionError,
        # reserved != 0 -> CorruptFileError. A 0.2 header always trips
        # the flag rule, even if the directory CRC happened to be 0.
        data, _ = sample()
        flags, reserved = struct.unpack_from("<I", data, 8)[0], \
            struct.unpack_from("<I", data, 60)[0]
        self.assertNotEqual(flags, 0)
        self.assertEqual(flags & ~1, 0)
        self.assertNotEqual(reserved, 0)  # fixture; flag covers CRC==0

    def test_every_directory_byte_flip_rejected_at_open_no_payload(self):
        data, _ = sample()
        tdir, tlen, bdir, blen = struct.unpack_from("<QQQQ", data, 16)
        header_and_dirs = 64 + tlen + blen
        for offset in list(range(tdir, tdir + tlen)) + \
                list(range(bdir, bdir + blen)):
            mutated = bytearray(data)
            mutated[offset] ^= 0x01
            handle = CountingBytesIO(bytes(mutated))
            with self.assertRaises(ChecksumError, msg=offset):
                HpsiReader(handle)
            # Header + directories only; 0 payload bytes read.
            self.assertLessEqual(handle.bytes_read, header_and_dirs)

    def test_downgrade_and_flag_variants_fail_closed(self):
        data, _ = sample()
        cases = []
        b = bytearray(data); struct.pack_into("<H", b, 6, 1)
        cases.append((fix_header_crc(b), UnsupportedVersionError))
        b = bytearray(data); struct.pack_into("<I", b, 8, 0)
        cases.append((fix_header_crc(b), CorruptFileError))
        b = bytearray(data); struct.pack_into("<I", b, 8, 3)
        cases.append((fix_header_crc(b), UnsupportedVersionError))
        b = bytearray(data); struct.pack_into("<I", b, 60, 0)
        cases.append((fix_header_crc(b), ChecksumError))
        # Future minor with flag: CRC still verified.
        b = bytearray(data); struct.pack_into("<H", b, 6, 3)
        struct.pack_into("<I", b, 60, 12345)
        cases.append((fix_header_crc(b), ChecksumError))
        # Legacy minor carrying a reserved value: rejected as before.
        b = bytearray(legacy(data)); struct.pack_into("<I", b, 60, 7)
        cases.append((fix_header_crc(b), CorruptFileError))
        for mutated, err in cases:
            with self.assertRaises(err):
                HpsiReader(io.BytesIO(mutated))
        # Future minor, flag clear, reserved 0: optional additions may
        # be skipped (defined minor compatibility), reads stay exact.
        b = bytearray(legacy(data)); struct.pack_into("<H", b, 6, 3)
        with HpsiReader(io.BytesIO(fix_header_crc(b))) as reader:
            self.assertEqual(reader.verify(), 5)


if __name__ == "__main__":
    unittest.main()
