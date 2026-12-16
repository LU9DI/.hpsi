"""CRC-recomputed semantic mutations must still fail closed at open.

CRC-32 is corruption detection, not authenticity (docs/threat-model.md):
an attacker can recompute the header and directory CRCs after editing
any field. The single-byte corpus (test_reader_mutation_fuzz.py) cannot
distinguish semantic validation from CRC mismatch, so here every
mutation is re-sealed with correct CRCs and must be rejected by the
semantic checks themselves (bounds, limits, unknown version/flags/
codec/dtype, overlap, coverage) with HpsiError at open -- never a
crash, unbounded allocation, or silent acceptance. The one documented
exception is pinned as such: a newer minor carrying flag bit 0 is
verified identically (docs/hpsi_format.md minor-compatibility rule).
In-tree corpus only; not an external audit/fuzz campaign, no gate
approved, G9 reopened with no final GO.
"""
import io
import struct
import unittest
import zlib

from hpsi import HpsiReader, build_container
from hpsi.format import HEADER_STRUCT, HpsiError, directory_crc32
from tests.test_container import sample_tensors


class CrcRecomputedMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = build_container(sample_tensors(), block_size=32)
        header = HEADER_STRUCT.unpack(cls.original[:64])
        cls.td, cls.bd = header[5], header[7]  # directory offsets

    def _reseal(self, data):
        fields = HEADER_STRUCT.unpack(data[:64])
        if fields[3] & 1:
            struct.pack_into("<I", data, 60, directory_crc32(
                bytes(data[fields[5]:fields[5] + fields[6]]),
                bytes(data[fields[7]:fields[7] + fields[8]])))
        struct.pack_into("<I", data, 56, 0)
        struct.pack_into("<I", data, 56,
                         zlib.crc32(bytes(data[:64])) & 0xFFFFFFFF)
        return bytes(data)

    def _mutate(self, offset, fmt, value):
        data = bytearray(self.original)
        struct.pack_into(fmt, data, offset, value)
        return self._reseal(data)

    def test_resealed_original_still_opens_and_verifies(self):
        # Control: resealing alone is not what rejects the mutations.
        with HpsiReader(io.BytesIO(self._reseal(bytearray(self.original)))) as r:
            r.verify()

    def test_header_field_mutations_rejected(self):
        cases = [
            ("major 1", 4, "<H", 1), ("legacy minor 1 with flag", 6, "<H", 1),
            ("unknown flag", 8, "<I", 2), ("flag cleared", 8, "<I", 0),
            ("header size 32", 12, "<I", 32),
            ("tensor dir overlaps header", 16, "<Q", 0),
            ("tensor dir offset huge", 16, "<Q", 2**63),
            ("tensor dir length huge", 24, "<Q", 2**40),
            ("tensor dir length 0", 24, "<Q", 0),
            ("block dir overlaps tensor dir", 32, "<Q", self.td),
            ("block dir length 0", 40, "<Q", 0),
            ("file length small", 48, "<Q", 64),
            ("file length huge", 48, "<Q", 2**40),
        ]
        for label, offset, fmt, value in cases:
            with self.subTest(label), self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(self._mutate(offset, fmt, value)))

    def test_newer_minor_with_flag_is_documented_compat(self):
        with HpsiReader(io.BytesIO(self._mutate(6, "<H", 99))) as r:
            r.verify()

    def test_tensor_directory_mutations_rejected(self):
        # First entry at td+4: id, name_len, rank, dtype, codec, name,
        # shape, logical_bytes, first_block, block_count.
        base = self.td + 4
        cases = [
            ("tensor count huge", self.td, "<I", 10**9),
            ("name_len 0", base + 4, "<H", 0),
            ("name_len 129", base + 4, "<H", 129),
            ("rank 9", base + 6, "<B", 9),
            ("dtype 99", base + 7, "<B", 99),
            ("codec 99", base + 8, "<H", 99),
            ("shape huge", base + 14, "<Q", 2**40),
            ("logical bytes mismatch", base + 22, "<Q", 999),
            ("first_block 99", base + 30, "<I", 99),
            ("block_count 99", base + 34, "<I", 99),
        ]
        for label, offset, fmt, value in cases:
            with self.subTest(label), self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(self._mutate(offset, fmt, value)))

    def test_block_directory_mutations_rejected(self):
        # First entry at bd+4: block_id, tensor_id, block_index,
        # reserved, logical_offset, payload_offset, stored_length,
        # logical_length, crc32, codec, flags.
        base = self.bd + 4
        cases = [
            ("block count huge", self.bd, "<I", 10**9),
            ("tensor_id 99", base + 4, "<I", 99),
            ("block_index 99", base + 8, "<I", 99),
            ("reserved nonzero", base + 12, "<I", 1),
            ("logical offset gap", base + 16, "<Q", 7),
            ("payload overlaps header", base + 24, "<Q", 0),
            ("payload offset huge", base + 24, "<Q", 2**63),
            ("stored length huge", base + 32, "<Q", 2**40),
            ("logical length mismatch", base + 40, "<Q", 999),
            ("codec 99", base + 52, "<H", 99),
            ("flags nonzero", base + 54, "<H", 1),
        ]
        for label, offset, fmt, value in cases:
            with self.subTest(label), self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(self._mutate(offset, fmt, value)))


if __name__ == "__main__":
    unittest.main()
