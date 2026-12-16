"""Deterministic multi-byte mutation corpus for the untrusted reader.

Extends tests/test_reader_mutation_fuzz.py (exhaustive single-byte) and
tests/test_reader_crc_recomputed_mutations.py (single-field, CRCs
re-sealed) to combinations: seeded random 2-16 byte mutations, zero/0xFF
range overwrites, and paired header-field mutations with CRCs re-sealed.
Invariant: never silently corrupt -- a mutation is rejected at open, or
opens but fails verify(), or (re-sealed header pairs only) verifies with
tensor payloads byte-identical to the original. CRC-32 is corruption
detection, not tamper resistance (docs/threat-model.md); this in-tree
corpus is not an external audit/fuzz campaign and approves no gate.
G9 reopened, no final GO.
"""
import io
import random
import struct
import unittest
import zlib

from hpsi import HpsiReader, build_container
from hpsi.format import HEADER_STRUCT, HpsiError, directory_crc32
from tests.test_container import sample_tensors

SEED = 20261216
RANDOM_CASES = 1500


class MultiByteMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = build_container(sample_tensors(), block_size=32)
        cls.expected = {t.name: t.data for t in sample_tensors()}

    def _check(self, data, label, allow_verified_identical=False):
        try:
            reader = HpsiReader(io.BytesIO(bytes(data)))
        except HpsiError:
            return "rejected"
        with reader:
            reader.metadata()
            try:
                reader.verify()
            except HpsiError:
                verified = False
            else:
                verified = True
            if verified:
                self.assertTrue(allow_verified_identical, label)
            for tensor in reader.tensors:
                try:
                    got = reader.read_tensor(tensor.name)
                except HpsiError:
                    self.assertFalse(verified, label)
                    continue
                self.assertIn(tensor.name, self.expected, label)
                self.assertEqual(got, self.expected[tensor.name], label)
        return "verified-identical" if verified else "verify-fails"

    def test_seeded_random_multibyte_mutations(self):
        rng = random.Random(SEED)
        counts = {}
        for case in range(RANDOM_CASES):
            data = bytearray(self.original)
            for _ in range(rng.randint(2, 16)):
                data[rng.randrange(len(data))] = rng.randrange(256)
            if bytes(data) == self.original:
                continue
            outcome = self._check(data, f"case={case}")
            counts[outcome] = counts.get(outcome, 0) + 1
        self.assertGreater(counts.get("rejected", 0), 0)
        self.assertGreater(counts.get("verify-fails", 0), 0)
        self.assertNotIn("verified-identical", counts)

    def test_range_overwrites(self):
        n = len(self.original)
        for start in range(0, n, 17):
            for length in (2, 8, 32, 64):
                for fill in (0x00, 0xFF):
                    data = bytearray(self.original)
                    data[start:start + length] = bytes([fill]) * length
                    if bytes(data) != self.original:
                        self._check(data, f"range {start}+{length}={fill:#x}")

    def test_resealed_header_field_pairs(self):
        # Paired numeric header mutations, CRCs re-sealed so only semantic
        # validation can reject; verified-identical allowed (e.g. a
        # documented-compatible minor bump), silent payload change is not.
        fields = [(8, "<H"), (10, "<H"), (12, "<I"), (16, "<Q"),
                  (24, "<Q"), (32, "<Q"), (40, "<Q"), (48, "<Q")]
        values = [0, 1, 2, 63, 64, 65, 2**16 - 1, 2**32 - 1]
        checked = 0
        for i, (off_a, fmt_a) in enumerate(fields):
            for off_b, fmt_b in fields[i + 1:]:
                for val in values:
                    data = bytearray(self.original)
                    for off, fmt in ((off_a, fmt_a), (off_b, fmt_b)):
                        cap = 2 ** (8 * struct.calcsize(fmt)) - 1
                        struct.pack_into(fmt, data, off, min(val, cap))
                    hdr = HEADER_STRUCT.unpack(data[:64])
                    if hdr[3] & 1 and hdr[5] + hdr[6] <= len(data) \
                            and hdr[7] + hdr[8] <= len(data):
                        struct.pack_into("<I", data, 60, directory_crc32(
                            bytes(data[hdr[5]:hdr[5] + hdr[6]]),
                            bytes(data[hdr[7]:hdr[7] + hdr[8]])))
                    struct.pack_into("<I", data, 56, 0)
                    struct.pack_into("<I", data, 56,
                                     zlib.crc32(bytes(data[:64])) & 0xFFFFFFFF)
                    if bytes(data) == self.original:
                        continue
                    self._check(data, f"pair {off_a},{off_b}={val}",
                                allow_verified_identical=True)
                    checked += 1
        self.assertGreater(checked, 100)


if __name__ == "__main__":
    unittest.main()
