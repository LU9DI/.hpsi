"""Exhaustive single-byte mutation corpus for the untrusted-input reader.

Threat model (docs/threat-model.md): a `.hpsi` container from any source
must not cause out-of-bounds reads, unbounded allocation, silent data
corruption, or code execution; residual risk noted no fuzz campaign
recorded. This is a deterministic in-tree corpus, not an external audit
or fuzz campaign, and it approves no gate.

Invariant pinned: every single-byte mutation (each offset set to 0x00,
0xFF, xor 0xFF, xor 0x01), every truncation, and trailing-byte appends
either raise HpsiError at open, or open but then fail verify() -- no
mutation silently verifies. Tensor reads on an open-accepted mutation
either raise HpsiError or return the original bytes, never corrupted
bytes. Header/directory/payload CRC-32 plus non-zero-padding rejection
in verify() are what make this hold; a regression in any of them fails
here with the exact offset/value.
"""
import io
import unittest

from hpsi import HpsiReader, build_container
from hpsi.format import HpsiError
from tests.test_container import sample_tensors


class ExhaustiveMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = build_container(sample_tensors(), block_size=32)
        cls.expected = {t.name: t.data for t in sample_tensors()}

    def _assert_never_silently_corrupt(self, data, label):
        try:
            reader = HpsiReader(io.BytesIO(bytes(data)))
        except HpsiError:
            return "rejected"
        with reader:
            reader.metadata()  # must not raise non-HpsiError either
            with self.assertRaises(HpsiError, msg=label):
                reader.verify()
            for tensor in reader.tensors:
                try:
                    got = reader.read_tensor(tensor.name)
                except HpsiError:
                    continue
                self.assertEqual(got, self.expected[tensor.name], label)
        return "accepted-but-verify-fails"

    def test_every_single_byte_mutation(self):
        counts = {"rejected": 0, "accepted-but-verify-fails": 0}
        for offset, byte in enumerate(self.original):
            for value in {0x00, 0xFF, byte ^ 0xFF, byte ^ 0x01} - {byte}:
                data = bytearray(self.original)
                data[offset] = value
                outcome = self._assert_never_silently_corrupt(
                    data, f"offset={offset} {byte:#04x}->{value:#04x}")
                counts[outcome] += 1
        # Both paths exercised: directory/header mutations reject at
        # open, payload/padding mutations open but fail verify().
        self.assertGreater(counts["rejected"], 0)
        self.assertGreater(counts["accepted-but-verify-fails"], 0)

    def test_every_truncation_and_trailing_append(self):
        for length in range(len(self.original)):
            self._assert_never_silently_corrupt(
                self.original[:length], f"truncated to {length}")
        for extra in (b"\x00", b"\x00" * 7, b"\x00" * 8, b"X" * 64):
            self._assert_never_silently_corrupt(
                self.original + extra, f"appended {len(extra)} bytes")


if __name__ == "__main__":
    unittest.main()
