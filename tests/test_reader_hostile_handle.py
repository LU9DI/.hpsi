"""Out-of-contract handle reads must fail closed, never hang/corrupt.

BinaryIO.read(n) must return at most n bytes. A buggy/hostile handle
returning more (even at EOF) drove _read_exact_at's remaining counter
negative and looped forever appending chunks -- unbounded allocation
from a single read_block()/verify()/open. Non-bytes returns leaked
TypeError/UnicodeDecodeError instead of a deterministic HpsiError.
G9 reopened, no final GO; in-tree corpus, not an external audit.
"""
import io
import unittest

from hpsi import HpsiReader, build_container
from hpsi.format import CorruptFileError, HpsiError
from tests.test_container import sample_tensors


class _Handle:
    def __init__(self, data):
        self._io = io.BytesIO(data)
        self.mode = None  # None = honest

    def seek(self, *a):
        return self._io.seek(*a)

    def tell(self):
        return self._io.tell()

    def close(self):
        self._io.close()

    def read(self, n=-1):
        chunk = self._io.read(n)
        if self.mode == "over":
            return chunk + b"X" * 64  # also non-empty at EOF: was a hang
        if self.mode == "str":
            return chunk.decode("latin1")
        if self.mode == "none":
            return None
        if self.mode == "int":
            return 7
        if self.mode == "bytearray":
            return bytearray(chunk)
        if self.mode == "memoryview":
            return memoryview(chunk)
        return chunk


class HostileHandleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_container(sample_tensors(), block_size=32)
        cls.expected = {t.name: t.data for t in sample_tensors()}

    def test_oversize_and_nonbytes_rejected_at_open(self):
        for mode in ("over", "str", "none", "int"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                handle.mode = mode
                with self.assertRaises(CorruptFileError):
                    HpsiReader(handle)

    def test_oversize_and_nonbytes_rejected_on_payload_and_verify(self):
        for mode in ("over", "str", "none", "int"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                reader = HpsiReader(handle)
                handle.mode = mode
                with self.assertRaises(HpsiError):
                    reader.read_block(0)
                with self.assertRaises(HpsiError):
                    reader.verify()
                handle.mode = None  # honest again: no state poisoned
                self.assertEqual(reader.read_tensor("weights"),
                                 self.expected["weights"])
                self.assertGreater(reader.verify(), 0)
                reader.close()

    def test_bytes_like_returns_still_accepted_exactly(self):
        for mode in ("bytearray", "memoryview"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                handle.mode = mode
                with HpsiReader(handle) as reader:
                    self.assertGreater(reader.verify(), 0)
                    for name, want in self.expected.items():
                        self.assertEqual(reader.read_tensor(name), want)


if __name__ == "__main__":
    unittest.main()
