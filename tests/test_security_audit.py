"""Security audit regressions: each case reproduced a real flaw first.

1. Tensor names "." / ".." / trailing-newline were accepted (path
   traversal if a consumer uses the name as a path; log/terminal
   injection via CLI inspect). NAME_RE used ``$``, which matches
   before a final newline.
2. Writer planned blocks by slicing/copying every chunk before the
   block-count limit check: a 4 MiB tensor with block_size=1 and
   max_blocks=1000 peaked at ~623 MB / 52 s before raising.
3. Codebook encode with K > 256 silently wrapped uint8 codes
   (nearest center 299 stored as 43): silent data corruption.
4. Representations built from untrusted payloads with codes outside
   the codebook crashed kernels with IndexError instead of a
   deterministic ValueError at construction.
"""

import io
import struct
import unittest

import numpy as np

from hpsi import HpsiReader, Limits, TensorInput, build_container
from hpsi import codec
from hpsi.format import CorruptFileError, WriterInputError


class TensorNameTests(unittest.TestCase):
    def test_writer_rejects_dot_and_newline_names(self):
        for name in (".", "..", "evil\n", "a\n"):
            with self.assertRaises(WriterInputError, msg=repr(name)):
                build_container([TensorInput(name, (1,), "u8", b"x")])

    def test_reader_rejects_dot_and_newline_names(self):
        # Craft containers whose tensor name is mutated in place to a
        # same-length forbidden name, bypassing the writer.
        for good, bad in (("aa", ".."), ("aa", "a\n"), ("a", ".")):
            data = bytearray(build_container(
                [TensorInput(good, (1,), "u8", b"x")], block_size=32))
            t_off = struct.unpack_from("<Q", data, 16)[0]
            name_pos = t_off + 4 + 10  # count + fixed record
            data[name_pos:name_pos + len(good)] = bad.encode("ascii")
            with self.assertRaises(CorruptFileError, msg=repr(bad)):
                HpsiReader(io.BytesIO(bytes(data)))

    def test_normal_dotted_names_still_accepted(self):
        data = build_container(
            [TensorInput("model.layers.0.weight", (1,), "u8", b"x")])
        with HpsiReader(io.BytesIO(data)) as reader:
            self.assertEqual(reader.tensors[0].name, "model.layers.0.weight")


class WriterAllocationTests(unittest.TestCase):
    def test_block_limit_checked_before_chunking(self):
        import tracemalloc
        data = b"\x00" * (4 * 1024 * 1024)
        tracemalloc.start()
        try:
            with self.assertRaises(WriterInputError):
                build_container(
                    [TensorInput("w", (len(data),), "u8", data)],
                    block_size=1, limits=Limits(max_blocks=1000))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # Before the fix this peaked at ~623 MB before raising.
        self.assertLess(peak, 50 * 1024 * 1024)


class CodebookIntegrityTests(unittest.TestCase):
    def test_encode_rejects_codebook_over_256(self):
        codebook = np.zeros((300, 8), dtype=np.float16)
        codebook[299] = 10.0
        w = np.full((1, 8), 10.0, dtype=np.float32)
        with self.assertRaises(ValueError):
            codec.encode_codebook(w, codebook)

    def test_train_rejects_k_over_256(self):
        w = np.zeros((64, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            codec.train_codebook(w, k=300, sample_size=64, iterations=1)

    def test_representation_rejects_out_of_range_codes(self):
        with self.assertRaises(ValueError):
            codec.CodebookRepresentation(
                np.array([[200]], dtype=np.uint8),
                np.zeros((16, 8), dtype=np.float16), (1, 8), 8)

    def test_representation_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            codec.CodebookRepresentation(
                np.zeros((2, 3), dtype=np.uint8),
                np.zeros((16, 8), dtype=np.float16), (1, 8), 8)

    def test_additive_representation_rejects_out_of_range_codes(self):
        with self.assertRaises(ValueError):
            codec.AdditiveRepresentation(
                np.array([[[200]]], dtype=np.uint8),
                np.zeros((1, 16, 8), dtype=np.float16), (1, 8), 8)

    def test_int_representation_rejects_bad_bits(self):
        with self.assertRaises(ValueError):
            codec.IntRepresentation(
                3, np.zeros((1, 4), dtype=np.uint8),
                np.ones((1, 1), dtype=np.float16), (1, 128), 128)


if __name__ == "__main__":
    unittest.main()
