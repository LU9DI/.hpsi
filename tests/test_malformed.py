import io
import struct
import unittest
import zlib

from hpsi import HpsiReader, Limits, TensorInput, build_container
from hpsi.format import (
    ChecksumError,
    CorruptFileError,
    HpsiError,
    InvalidMagicError,
    LimitExceededError,
    TruncatedFileError,
    UnsupportedVersionError,
)
from tests.test_container import (fix_directory_crc, fix_header_crc,
                                  sample_tensors)


def base() -> bytearray:
    return bytearray(build_container(sample_tensors(), block_size=32))


def open_bytes(data: bytes, limits=None):
    return HpsiReader(io.BytesIO(data), limits=limits) if limits else HpsiReader(io.BytesIO(data))


class HeaderTests(unittest.TestCase):
    def test_bad_magic(self):
        data = base(); data[0:4] = b"XXXX"
        with self.assertRaises(InvalidMagicError):
            open_bytes(fix_header_crc(data))

    def test_unsupported_major(self):
        data = base(); struct.pack_into("<H", data, 4, 9)
        with self.assertRaises(UnsupportedVersionError):
            open_bytes(fix_header_crc(data))

    def test_unknown_flags(self):
        data = base(); struct.pack_into("<I", data, 8, 2)  # unknown flag bit (bit 0 = directory CRC)
        with self.assertRaises(UnsupportedVersionError):
            open_bytes(fix_header_crc(data))

    def test_bad_header_crc(self):
        data = base(); data[20] ^= 0xFF
        with self.assertRaises(ChecksumError):
            open_bytes(bytes(data))

    def test_truncated(self):
        for cut in (0, 10, 63, 64, 100):
            with self.assertRaises(HpsiError, msg=f"cut={cut}"):
                open_bytes(bytes(base()[:cut]))

    def test_declared_length_mismatch(self):
        data = base(); struct.pack_into("<Q", data, 48, len(data) + 8)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_header_crc(data))

    def test_directory_out_of_bounds(self):
        data = base(); struct.pack_into("<Q", data, 16, len(data) + 1000)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_header_crc(data))

    def test_directory_overlaps_header(self):
        data = base(); struct.pack_into("<Q", data, 16, 0)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_header_crc(data))


class DirectoryTests(unittest.TestCase):
    def _dirs(self, data):
        t_off, t_len, b_off, b_len = struct.unpack_from("<QQQQ", data, 16)
        return t_off, t_len, b_off, b_len

    def test_duplicate_tensor_name(self):
        data = bytearray(build_container(
            [TensorInput("aa", (1,), "u8", b"x"),
             TensorInput("bb", (1,), "u8", b"y")], block_size=32))
        t_off, _, _, _ = self._dirs(data)
        # Second record starts after count+fixed+name+shape+tail of first.
        second_name = t_off + 4 + (10 + 2 + 8 + 16) + 10
        data[second_name : second_name + 2] = b"aa"
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_unknown_dtype(self):
        data = base()
        t_off, _, _, _ = self._dirs(data)
        data[t_off + 4 + 7] = 99  # dtype byte in first fixed record
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_shape_overflow(self):
        data = base()
        t_off, _, _, _ = self._dirs(data)
        # First tensor "bias" shape (8,) u64 after name
        shape_pos = t_off + 4 + 10 + 4
        struct.pack_into("<Q", data, shape_pos, 2**62)
        with self.assertRaises(HpsiError):
            open_bytes(fix_directory_crc(data))

    def test_block_payload_out_of_bounds(self):
        data = base()
        _, _, b_off, _ = self._dirs(data)
        struct.pack_into("<Q", data, b_off + 4 + 24, len(data) + 5000)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_block_unknown_tensor(self):
        data = base()
        _, _, b_off, _ = self._dirs(data)
        struct.pack_into("<I", data, b_off + 4 + 4, 999)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_duplicate_block_id(self):
        data = base()
        _, _, b_off, _ = self._dirs(data)
        first_id = struct.unpack_from("<I", data, b_off + 4)[0]
        struct.pack_into("<I", data, b_off + 4 + 56, first_id)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_logical_coverage_gap(self):
        data = base()
        _, _, b_off, _ = self._dirs(data)
        # Move a weights block logical offset (last blocks) -> gap/overlap
        struct.pack_into("<Q", data, b_off + 4 + 16, 12345)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_overlapping_payloads(self):
        data = base()
        _, _, b_off, _ = self._dirs(data)
        first_payload = struct.unpack_from("<Q", data, b_off + 4 + 24)[0]
        struct.pack_into("<Q", data, b_off + 4 + 56 + 24, first_payload)
        with self.assertRaises(CorruptFileError):
            open_bytes(fix_directory_crc(data))

    def test_corrupt_payload_checksum_on_read(self):
        data = base()
        with open_bytes(bytes(data)) as reader:
            block = reader.blocks[0]
        data[block.payload_offset] ^= 0x01
        with open_bytes(bytes(data)) as reader:
            with self.assertRaises(ChecksumError):
                reader.read_block(block.block_id)


class LimitTests(unittest.TestCase):
    def test_tensor_count_limit(self):
        with self.assertRaises(LimitExceededError):
            open_bytes(bytes(base()), limits=Limits(max_tensors=1))

    def test_block_count_limit(self):
        with self.assertRaises(LimitExceededError):
            open_bytes(bytes(base()), limits=Limits(max_blocks=1))

    def test_file_size_limit(self):
        with self.assertRaises(LimitExceededError):
            open_bytes(bytes(base()), limits=Limits(max_file_bytes=10))

    def test_directory_limit(self):
        with self.assertRaises(LimitExceededError):
            open_bytes(bytes(base()), limits=Limits(max_directory_bytes=8))

    def test_limits_reject_non_positive_int_caps(self):
        for kwargs in ({"max_tensors": True}, {"max_tensors": 0},
                       {"max_file_bytes": float("inf")},
                       {"max_blocks": 1.5}, {"max_rank": "8"}):
            with self.assertRaises(ValueError):
                Limits(**kwargs)

    def test_reader_rejects_non_limits_instance(self):
        # A duck-typed limits object bypasses Limits.__post_init__, so
        # inf/bool caps would silently disable allocation limits
        # (FR-009); None must fail deterministically, not AttributeError.
        import types
        fake = types.SimpleNamespace(
            **{name: float("inf") for name in Limits().__dict__})
        for limits in (fake, None, True):
            with self.assertRaises(TypeError):
                HpsiReader(io.BytesIO(bytes(base())), limits=limits)

    def test_block_size_limit(self):
        with self.assertRaises(LimitExceededError):
            open_bytes(bytes(base()), limits=Limits(max_block_bytes=4))


if __name__ == "__main__":
    unittest.main()
