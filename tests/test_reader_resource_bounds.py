"""Extreme declared sizes must be rejected before proportional allocation.

Threat-model residual (docs/threat-model.md): resource exhaustion via
crafted shapes/counts. The mutation corpora prove rejection; this pins
that rejection is also cheap: every size/count/offset field set to its
field maximum (CRCs re-sealed, so semantic limits do the rejecting)
must fail at open with HpsiError while allocating far less than the
declared size -- no allocation proportional to attacker-controlled
metadata. In-tree corpus only; whole-model memory on real artifacts
remains unbounded by measurement (G0/T18), no gate approved, G9
reopened with no final GO.
"""
import io
import struct
import tracemalloc
import unittest
import zlib

from hpsi import DEFAULT_LIMITS, STRICT_LIMITS, HpsiReader, build_container
from hpsi.format import HEADER_STRUCT, HpsiError, directory_crc32
from tests.test_container import sample_tensors

# Generous vs. observed peaks (<8 KiB) yet orders of magnitude below
# every declared size below, so a proportional allocation fails here.
PEAK_CAP = 1024**2


class ReaderResourceBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = build_container(sample_tensors(), block_size=32)
        header = HEADER_STRUCT.unpack(cls.original[:64])
        cls.td, cls.bd = header[5], header[7]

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

    def _mutate(self, mutations):
        data = bytearray(self.original)
        for offset, fmt, value in mutations:
            struct.pack_into(fmt, data, offset, value)
        return self._reseal(data)

    def _assert_rejected_cheaply(self, data, limits=DEFAULT_LIMITS):
        tracemalloc.start()
        try:
            with self.assertRaises(HpsiError):
                HpsiReader(io.BytesIO(data), limits=limits)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, PEAK_CAP)

    def test_control_opens_and_verifies(self):
        with HpsiReader(io.BytesIO(self._reseal(bytearray(self.original)))) as r:
            r.verify()

    def test_field_maxima_rejected_cheaply(self):
        td, bd = self.td, self.bd
        cases = [
            ("tensor count u32 max", [(td, "<I", 2**32 - 1)]),
            ("block count u32 max", [(bd, "<I", 2**32 - 1)]),
            ("tensor dir offset u64 max", [(16, "<Q", 2**64 - 1)]),
            ("tensor dir length u64 max", [(24, "<Q", 2**64 - 1)]),
            ("block dir offset u64 max", [(32, "<Q", 2**64 - 1)]),
            ("block dir length u64 max", [(40, "<Q", 2**64 - 1)]),
            ("declared file length u64 max", [(48, "<Q", 2**64 - 1)]),
            ("name_len u16 max", [(td + 8, "<H", 2**16 - 1)]),
            ("rank u8 max", [(td + 10, "<B", 255)]),
            ("shape dim u64 max", [(td + 18, "<Q", 2**64 - 1)]),
            ("logical bytes u64 max", [(td + 26, "<Q", 2**64 - 1)]),
            ("block logical offset u64 max", [(bd + 20, "<Q", 2**64 - 1)]),
            ("block payload offset u64 max", [(bd + 28, "<Q", 2**64 - 1)]),
            ("block stored length u64 max", [(bd + 36, "<Q", 2**64 - 1)]),
            ("block logical length u64 max", [(bd + 44, "<Q", 2**64 - 1)]),
        ]
        for label, mutations in cases:
            with self.subTest(label):
                self._assert_rejected_cheaply(self._mutate(mutations))

    def test_all_maxima_combined_rejected_cheaply(self):
        td, bd = self.td, self.bd
        data = self._mutate([
            (td, "<I", 2**32 - 1), (bd, "<I", 2**32 - 1),
            (24, "<Q", 2**64 - 1), (40, "<Q", 2**64 - 1),
            (48, "<Q", 2**64 - 1),
        ])
        self._assert_rejected_cheaply(data)

    def test_at_cap_counts_in_tiny_file_rejected_cheaply(self):
        # Counts exactly at DEFAULT_LIMITS caps pass the count check;
        # the truncated directory must then reject without
        # materialising cap-sized descriptor lists.
        for label, offset, cap in (("tensors", self.td, 100_000),
                                   ("blocks", self.bd, 1_000_000)):
            with self.subTest(label):
                self._assert_rejected_cheaply(
                    self._mutate([(offset, "<I", cap)]))

    def test_strict_profile_rejects_below_default_cap_cheaply(self):
        # 50k tensors is under the default cap but over STRICT_LIMITS.
        data = self._mutate([(self.td, "<I", 50_000)])
        self._assert_rejected_cheaply(data, limits=STRICT_LIMITS)


if __name__ == "__main__":
    unittest.main()
