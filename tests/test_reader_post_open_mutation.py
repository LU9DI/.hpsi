"""Post-open file mutation must not keep stale integrity assurance.

Payload CRCs already caught payload swaps, but appending trailing
bytes after open left verify() reporting success on a file that was
no longer the one parsed, and a same-size header/directory swap was
never re-read. verify() re-pins file length and a header+
directory digest at the end of each CRC pass; read_block() re-pins
length and the same digest once, before returning bytes.
Restoring the original bytes verifies again (no sticky failure).
G9 reopened, no final GO; in-tree corpus, not an external audit.
"""
import io
import unittest

from hpsi import HpsiReader, build_container
from hpsi.format import ChecksumError, CorruptFileError, TruncatedFileError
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
                # end re-pin catches append/swap; a pre-verify
                # truncation surfaces from the payload read itself
                with self.assertRaises(
                        (CorruptFileError, TruncatedFileError)):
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

    def test_lying_tell_cannot_hide_post_open_append(self):
        # tell() capped at the opened length hid an append from
        # the length re-pin; the re-pin now probes past pinned EOF.
        class Lying(io.BytesIO):
            cap = None

            def tell(self):
                pos = super().tell()
                return min(pos, self.cap) if self.cap is not None else pos

        bio = Lying(self.data)
        reader = HpsiReader(bio)
        bio.cap = len(self.data)
        bio.seek(0, 2)
        bio.write(b"EVIL")
        with self.assertRaises(CorruptFileError):
            reader.verify()
        with self.assertRaises(CorruptFileError):
            reader.read_block(reader.blocks[0].block_id)

    def test_nonzero_padding_after_open_rejected_at_read_block(self):
        bio, reader = self._reader()
        self.assertTrue(reader._padding_ranges)
        start, _ = reader._padding_ranges[0]
        bio.seek(start)
        bio.write(b"\xff")
        with self.assertRaises(CorruptFileError):
            reader.read_block(reader.blocks[0].block_id)
        with self.assertRaises(CorruptFileError):
            reader.verify()

    def test_restoring_original_bytes_verifies_again(self):
        bio, reader = self._reader()
        bio.seek(0, 2)
        bio.write(b"EVIL")
        with self.assertRaises(CorruptFileError):
            reader.verify()
        bio.truncate(len(self.data))
        self.assertEqual(reader.verify(), len(reader.blocks))

    def test_mutation_landing_during_open_rejected_at_open(self):
        # Torn parse: append/truncate/header-or-directory flip
        # landing after the length probe / after those bytes were
        # read opened successfully; only a later verify() caught
        # it. End-of-parse re-pin must reject at open. Triggers
        # 1..4 = after probe/header/tensor-dir/block-dir reads.
        _, probe = self._reader()
        # flip only regions already read by that trigger, so the
        # end-of-parse re-pin (not header/dir CRC) must catch it
        flips = {1: (), 2: (0,),
                 3: (0, probe.header.tensor_dir_offset),
                 4: (0, probe.header.tensor_dir_offset,
                     probe.header.block_dir_offset)}
        for trigger in (1, 2, 3, 4):
            for kind in ("append", "truncate") + flips[trigger]:
                with self.subTest(trigger=trigger, kind=kind):
                    outer = self

                    class Mutating(io.BytesIO):
                        reads = 0

                        def read(self, n=-1):
                            out = super().read(n)
                            self.reads += 1
                            if self.reads == trigger:
                                pos = self.tell()
                                if kind == "append":
                                    self.seek(0, 2)
                                    self.write(b"EVIL")
                                elif kind == "truncate":
                                    self.truncate(len(outer.data) - 1)
                                else:
                                    self.seek(kind)
                                    byte = super().read(1)
                                    self.seek(kind)
                                    self.write(bytes([byte[0] ^ 0xFF]))
                                self.seek(pos)
                            return out

                    with self.assertRaises(CorruptFileError):
                        HpsiReader(Mutating(self.data))


class SingleEndRepinCostTests(unittest.TestCase):
    """Start+end re-pins doubled header+directory bytes per block
    read (FR-008 cost) with no semantic gain: the end re-pin runs
    before bytes/assurance are returned, so it alone catches
    pre-read and mid-read mutation. Pin exactly one re-pin."""

    def test_read_block_reads_payload_plus_one_repin(self):
        data = build_container(sample_tensors(), block_size=32)

        class Counting(io.BytesIO):
            bytes_read = 0

            def read(self, n=-1):
                out = super().read(n)
                self.bytes_read += len(out)
                return out

        handle = Counting(data)
        reader = HpsiReader(handle)
        after_open = handle.bytes_read
        block = reader.blocks[0]
        self.assertTrue(reader.read_block(block.block_id))
        repin = (sum(size for _, size in reader._directory_regions)
                 + sum(stop - start
                       for start, stop in reader._padding_ranges))
        self.assertEqual(handle.bytes_read - after_open,
                         block.stored_length + repin)


if __name__ == "__main__":
    unittest.main()


class ZeroLengthReadMutationTests(unittest.TestCase):
    """Zero-length reads bypassed every re-pin (no block touched):
    append after open and use-after-close both returned b""."""

    @classmethod
    def setUpClass(cls):
        cls.data = build_container(sample_tensors(), block_size=32)

    def test_honest_zero_range_still_empty(self):
        reader = HpsiReader(io.BytesIO(self.data))
        self.assertEqual(reader.read_range(reader.tensors[0].name, 0, 0), b"")

    def test_zero_range_after_append_rejected(self):
        bio = io.BytesIO(self.data)
        reader = HpsiReader(bio)
        bio.seek(0, 2)
        bio.write(b"EVIL")
        with self.assertRaises(CorruptFileError):
            reader.read_range(reader.tensors[0].name, 0, 0)

    def test_zero_range_after_close_rejected(self):
        reader = HpsiReader(io.BytesIO(self.data))
        reader.close()
        with self.assertRaises(ValueError):
            reader.read_range(reader.tensors[0].name, 0, 0)


class VerifyMidPassPayloadFlipTests(unittest.TestCase):
    """Payload flipped after its block CRC passed in verify()'s
    first pass escaped the end re-pin (length/directory/padding
    only): verify() reported success on a now-corrupt file."""

    @classmethod
    def setUpClass(cls):
        cls.data = build_container(sample_tensors(), block_size=32)

    def test_flip_after_block_checked_rejected_then_restore_ok(self):
        probe = HpsiReader(io.BytesIO(self.data))
        first = probe.blocks[0]
        end = first.payload_offset + first.stored_length
        outer = self

        class Mutating(io.BytesIO):
            armed = False
            done = False

            def read(self, n=-1):
                out = super().read(n)
                if self.armed and not self.done and self.tell() == end:
                    self.done = True
                    pos = self.tell()
                    self.seek(first.payload_offset)
                    byte = super().read(1)
                    self.seek(first.payload_offset)
                    self.write(bytes([byte[0] ^ 0xFF]))
                    self.seek(pos)
                return out

        bio = Mutating(self.data)
        reader = HpsiReader(bio)
        bio.armed = True
        with self.assertRaises(ChecksumError):
            reader.verify()
        self.assertTrue(bio.done)
        bio.seek(first.payload_offset)
        byte = bio.read(1)
        bio.seek(first.payload_offset)
        bio.write(bytes([byte[0] ^ 0xFF]))  # restore: no sticky fail
        bio.armed = False
        self.assertEqual(reader.verify(), len(reader.blocks))
