import io
import struct
import unittest
import zlib

from hpsi import HpsiReader, TensorInput, build_container
from hpsi.format import WriterInputError


def sample_tensors():
    return [
        TensorInput("weights", (4, 8), "f32", bytes(range(128))),
        TensorInput("bias", (8,), "f16", b"\x01\x02" * 8),
        TensorInput("ids", (3,), "i64", struct.pack("<3q", 10, -20, 30)),
    ]


class RoundTripTests(unittest.TestCase):
    def test_round_trip_metadata_and_blocks(self):
        data = build_container(sample_tensors(), block_size=32)
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual([t.name for t in reader.tensors],
                             ["bias", "ids", "weights"])  # sorted
            weights = reader.tensor("weights")
            self.assertEqual(weights.shape, (4, 8))
            self.assertEqual(weights.logical_bytes, 128)
            self.assertEqual(weights.block_count, 4)
            joined = b"".join(
                reader.read_tensor_block("weights", i) for i in range(4)
            )
            self.assertEqual(joined, bytes(range(128)))
            self.assertEqual(reader.verify(), len(reader.blocks))

    def test_determinism(self):
        a = build_container(sample_tensors(), block_size=32)
        b = build_container(list(reversed(sample_tensors())), block_size=32)
        self.assertEqual(a, b)

    def test_random_access_ignores_corrupt_neighbour(self):
        data = bytearray(build_container(sample_tensors(), block_size=32))
        with HpsiReader(io.BytesIO(bytes(data))) as reader:
            blocks = reader.blocks
            target = blocks[-1]
            neighbour = blocks[0]
        data[neighbour.payload_offset] ^= 0xFF
        with HpsiReader(io.BytesIO(bytes(data))) as reader:
            # Inspection/metadata does not load payloads.
            self.assertEqual(len(reader.metadata()["tensors"]), 3)
            self.assertEqual(
                reader.read_block(target.block_id),
                bytes(range(128))[96:128],
            )
            with self.assertRaises(Exception):
                reader.verify()

    def test_empty_container(self):
        data = build_container([])
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.tensors, ())  # immutable directory
            self.assertEqual(reader.verify(), 0)


class WriterValidationTests(unittest.TestCase):
    def test_rejects_duplicate_names(self):
        tensors = [TensorInput("a", (1,), "u8", b"x"),
                   TensorInput("a", (1,), "u8", b"y")]
        with self.assertRaises(WriterInputError):
            build_container(tensors)

    def test_rejects_data_length_mismatch(self):
        with self.assertRaises(WriterInputError):
            build_container([TensorInput("a", (4,), "f32", b"short")])

    def test_rejects_bad_name_dtype_shape(self):
        for tensor in (
            TensorInput("bad name!", (1,), "u8", b"x"),
            TensorInput("a", (1,), "f64", b"12345678"),
            TensorInput("a", (0,), "u8", b""),
            TensorInput("a", (), "u8", b"x"),
        ):
            with self.assertRaises(WriterInputError, msg=str(tensor)):
                build_container([tensor])

    def test_rejects_bad_block_size(self):
        with self.assertRaises(WriterInputError):
            build_container(sample_tensors(), block_size=0)


def fix_header_crc(data: bytearray) -> bytes:
    struct.pack_into("<I", data, 56, 0)
    struct.pack_into("<I", data, 56, zlib.crc32(bytes(data[:64])) & 0xFFFFFFFF)
    return bytes(data)


def fix_directory_crc(data: bytearray) -> bytes:
    """Recompute format-0.2 directory CRC + header CRC after crafting
    a directory mutation, so parser validation (not the checksum) is
    what a malformed-directory test exercises."""
    t_off, t_len, b_off, b_len = struct.unpack_from("<QQQQ", data, 16)
    struct.pack_into("<I", data, 60, zlib.crc32(
        bytes(data[b_off:b_off + b_len]),
        zlib.crc32(bytes(data[t_off:t_off + t_len]))) & 0xFFFFFFFF)
    return fix_header_crc(data)


class ReadTensorTests(unittest.TestCase):
    def test_read_tensor_and_iter_blocks(self):
        import tempfile
        from pathlib import Path

        from hpsi import HpsiReader, write_container

        tensors = sample_tensors()
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", tensors,
                                   block_size=16)
            with HpsiReader.open(path) as reader:
                for tensor in tensors:
                    self.assertEqual(reader.read_tensor(tensor.name),
                                     tensor.data)
                    self.assertEqual(
                        b"".join(reader.iter_tensor_blocks(tensor.name)),
                        tensor.data)
                with self.assertRaises(KeyError):
                    reader.read_tensor("nope")
                with self.assertRaises(KeyError):
                    list(reader.iter_tensor_blocks("nope"))
