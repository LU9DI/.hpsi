"""Post-open file mutation must not keep stale integrity assurance.

Payload CRCs already caught payload swaps, but appending trailing
bytes after open left verify() reporting success on a file that was
no longer the one parsed, and a same-size header/directory swap was
never re-read. verify() now re-pins file length and a header+
directory digest at start and end; read_block() re-pins length and the same digest.
Restoring the original bytes verifies again (no sticky failure).
G9 reopened, no final GO; in-tree corpus, not an external audit.
"""
import io
import unittest

from hpsi import HpsiReader, build_container
from hpsi.format import ChecksumError, CorruptFileError
from tests.test_container import sample_tensors


class PostOpenMutationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_container(sample_tensors(), block_size=32)

    def _reader(self):
        bio = io.BytesIO(self.data)
        return bio, HpsiReader(bio)

    def test_honest_unchanged_still_verifies_and_reads(self):
        _, reader = self._reader()
        self.assertEqual(reader.verify(), len(reader.blocks))
        self.assertTrue(reader.read_block(reader.blocks[0].block_id))

    def test_append_after_open_rejected_at_verify_and_read(self):
        bio, reader = self._reader()
        bio.seek(0, 2)
        bio.write(b"EVIL")
        with self.assertRaises(CorruptFileError):
            reader.verify()
        with self.assertRaises(CorruptFileError):
            reader.read_block(reader.blocks[0].block_id)

    def test_truncate_after_open_rejected(self):
        for size in (len(self.data) - 1, len(self.data) // 2):
            with self.subTest(size=size):
                bio, reader = self._reader()
                bio.truncate(size)
                with self.assertRaises(CorruptFileError):
                    reader.verify()

    def test_same_size_header_and_directory_swap_rejected(self):
        _, probe = self._reader()
        offsets = (0, probe.header.tensor_dir_offset,
                   probe.header.block_dir_offset)
        for offset in offsets:
            with self.subTest(offset=offset):
                bio, reader = self._reader()
                bio.seek(offset)
                original = bio.read(1)
                bio.seek(offset)
                bio.write(bytes([original[0] ^ 0xFF]))
                with self.assertRaises(CorruptFileError):
                    reader.verify()

    def test_payload_swap_still_checksum_error(self):
        bio, reader = self._reader()
        block = reader.blocks[0]
        bio.seek(block.payload_offset)
        original = bio.read(1)
        bio.seek(block.payload_offset)
        bio.write(bytes([original[0] ^ 0xFF]))
        with self.assertRaises(ChecksumError):
            reader.verify()
        with self.assertRaises(ChecksumError):
            reader.read_block(block.block_id)

    def test_mutation_landing_mid_read_block_rejected(self):
        # verify() already re-pins at the end; read_block() only
        # re-pinned before the payload read, so an append/truncate
        # landing during the read returned bytes as if from the
        # file parsed at open.
        for mutate in ("append", "truncate"):
            with self.subTest(mutate=mutate):
                outer = self

                class Mutating(io.BytesIO):
                    armed = False

                    def read(self, n=-1):
                        out = super().read(n)
                        if self.armed:
                            self.armed = False
                            pos = self.tell()
                            if mutate == "append":
                                self.seek(0, 2)
                                self.write(b"EVIL")
                            else:
                                self.truncate(len(outer.data) - 1)
                            self.seek(pos)
                        return out

                bio = Mutating(self.data)
                reader = HpsiReader(bio)
                bio.armed = True
                with self.assertRaises(CorruptFileError):
                    reader.read_block(reader.blocks[0].block_id)

    def test_same_size_directory_swap_rejected_at_read_block(self):
        # Payload intact, so CRC alone passed: read_block() must
        # re-pin the header/directory digest like verify(), both
        # for a swap before the read and one landing mid-read.
        _, probe = self._reader()
        offsets = (0, probe.header.tensor_dir_offset,
                   probe.header.block_dir_offset)
        for offset in offsets:
            with self.subTest(offset=offset):
                bio, reader = self._reader()
                bio.seek(offset)
                original = bio.read(1)
                bio.seek(offset)
                bio.write(bytes([original[0] ^ 0xFF]))
                with self.assertRaises(CorruptFileError):
                    reader.read_block(reader.blocks[0].block_id)
        payload_at = [-1]

        class Mutating(io.BytesIO):
            armed = False

            def read(self, n=-1):
                at_payload = self.tell() == payload_at[0]
                out = super().read(n)
                if self.armed and at_payload:
                    self.armed = False
                    pos = self.tell()
                    self.seek(0)
                    first = super().read(1)
                    self.seek(0)
                    self.write(bytes([first[0] ^ 0xFF]))
                    self.seek(pos)
                return out

        bio = Mutating(self.data)
        reader = HpsiReader(bio)
        payload_at[0] = reader.blocks[0].payload_offset
        bio.armed = True
        with self.assertRaises(CorruptFileError):
            reader.read_block(reader.blocks[0].block_id)

    def test_restoring_original_bytes_verifies_again(self):
        bio, reader = self._reader()
        bio.seek(0, 2)
        bio.write(b"EVIL")
        with self.assertRaises(CorruptFileError):
            reader.verify()
        bio.truncate(len(self.data))
        self.assertEqual(reader.verify(), len(reader.blocks))


if __name__ == "__main__":
    unittest.main()
