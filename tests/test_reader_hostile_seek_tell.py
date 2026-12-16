"""Out-of-contract seek/tell must fail closed, never leak/misread.

A non-int tell() leaked TypeError (str/None) or was silently
accepted (float file length); a seek landing elsewhere read the
wrong region relying on CRC luck; a tell() understating the real
length hid trailing bytes past the reported EOF; seek/tell/read
raising leaked ValueError/OSError (use-after-close keeps its
pinned ValueError).
Position is validated via tell(), so seek() returning None (some
wrappers) stays accepted. G9 reopened, no final GO; in-tree
corpus, not an external audit.
"""
import io
import unittest

from hpsi import HpsiReader, build_container
from hpsi.format import CorruptFileError
from tests.test_container import sample_tensors


class _Handle:
    def __init__(self, data):
        self._io = io.BytesIO(data)
        self.mode = None  # None = honest

    def seek(self, offset, whence=0):
        if self.mode == "seek_raise":
            raise OSError("hostile seek")
        if self.mode == "seek_shift" and whence == 0:
            offset += 1
        if self.mode == "seek_noop" and whence == 0:
            return self._io.tell()
        result = self._io.seek(offset, whence)
        return None if self.mode == "seek_none" else result

    def tell(self):
        if self.mode == "tell_raise":
            raise ValueError("hostile tell")
        pos = self._io.tell()
        return {
            "tell_str": "x", "tell_none": None, "tell_float": float(pos),
            "tell_bool": True, "tell_neg": -5,
        }.get(self.mode, pos)

    def read(self, n=-1):
        if self.mode == "read_raise":
            raise OSError("hostile read")
        return self._io.read(n)

    def close(self):
        self._io.close()


class HostileSeekTellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_container(sample_tensors(), block_size=32)
        cls.expected = {t.name: t.data for t in sample_tensors()}

    def test_nonint_tell_rejected_at_open(self):
        for mode in ("tell_str", "tell_none", "tell_float",
                     "tell_bool", "tell_neg", "tell_raise",
                     "seek_raise", "read_raise"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                handle.mode = mode
                with self.assertRaises(CorruptFileError):
                    HpsiReader(handle)

    def test_mislanding_seek_rejected_at_open_payload_verify(self):
        for mode in ("seek_shift", "seek_noop"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                handle.mode = mode
                with self.assertRaises(CorruptFileError):
                    HpsiReader(handle)
                handle = _Handle(self.data)
                reader = HpsiReader(handle)
                handle.mode = mode
                with self.assertRaises(CorruptFileError):
                    reader.read_block(0)
                with self.assertRaises(CorruptFileError):
                    reader.verify()
                handle.mode = None  # honest again: no state poisoned
                self.assertEqual(reader.read_tensor("weights"),
                                 self.expected["weights"])
                self.assertGreater(reader.verify(), 0)
                reader.close()

    def test_raising_handle_rejected_on_payload_and_verify(self):
        for mode in ("seek_raise", "tell_raise", "read_raise",
                     "tell_str", "tell_float"):
            with self.subTest(mode=mode):
                handle = _Handle(self.data)
                reader = HpsiReader(handle)
                handle.mode = mode
                with self.assertRaises(CorruptFileError):
                    reader.read_block(0)
                with self.assertRaises(CorruptFileError):
                    reader.verify()
                reader.close()

    def test_lying_tell_cannot_hide_trailing_bytes(self):
        class LyingTell(_Handle):
            def tell(self):
                pos = self._io.tell()
                return min(pos, len(HostileSeekTellTests.data))

        with self.assertRaises(CorruptFileError):
            HpsiReader(LyingTell(self.data + b"HIDDEN" * 100))

    def test_use_after_close_keeps_pinned_valueerror(self):
        reader = HpsiReader(io.BytesIO(self.data))
        reader.close()
        with self.assertRaises(ValueError):
            reader.read_block(0)
        with self.assertRaises(ValueError):
            reader.verify()

    def test_seek_returning_none_still_accepted_exactly(self):
        handle = _Handle(self.data)
        handle.mode = "seek_none"
        with HpsiReader(handle) as reader:
            self.assertEqual(reader.read_tensor("weights"),
                             self.expected["weights"])
            self.assertGreater(reader.verify(), 0)


if __name__ == "__main__":
    unittest.main()
