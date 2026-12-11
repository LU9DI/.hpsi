"""Audit B-05: writer must not materialise multiple container copies.

Origem: pendência de auditoria B-05 registrada em ideias-HPSI.md.
Hashes dourados capturados da implementação anterior (pré-refatoração)
para provar saída bit-idêntica.
"""

from __future__ import annotations

import hashlib
import struct
import tempfile
import tracemalloc
import unittest
from array import array
from pathlib import Path

from hpsi import TensorInput, build_container, write_container
from hpsi.format import Limits, WriterInputError

SAMPLE = [
    TensorInput("weights", (4, 8), "f32", bytes(range(128))),
    TensorInput("bias", (8,), "f16", b"\x01\x02" * 8),
    TensorInput("ids", (3,), "i64", struct.pack("<3q", 10, -20, 30)),
]
# sha256 da saída da implementação com cópias múltiplas (antes do B-05)
GOLDEN = {
    256 * 1024: "ceb5aa49503da462f5cb2c1f1b26178d8cc933331510107c13f6d1383a642ef6",
    16: "41cf969b1ac7af27afe344e644e84495da6317b7a4424b944f3d3bc589281406",
    7: "0094de56589a52e48c627bf3691f0e48f87deead342ea14cfa0e242e3ffd1229",
}


class SingleBufferWriterTests(unittest.TestCase):
    def test_output_bit_identical_to_previous_implementation(self) -> None:
        for block_size, digest in GOLDEN.items():
            out = build_container(SAMPLE, block_size=block_size)
            self.assertEqual(hashlib.sha256(out).hexdigest(), digest)
        empty = build_container([])
        self.assertEqual(
            hashlib.sha256(empty).hexdigest(),
            "d6d50aa2bd7847760aa9efd0e1b0888220305956d8024546e74f8ae896c85bf4",
        )

    def test_peak_is_not_multiple_copies(self) -> None:
        data = bytes(4 * 1024 * 1024)
        tensors = [TensorInput("w", (2 * 1024 * 1024,), "f16", data)]
        tracemalloc.start()
        try:
            out = build_container(tensors, block_size=65536)
            _, build_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # Antes do B-05: pico ~4,0x a entrada. Agora: buffer + bytes
        # de retorno coexistem (~2x), sem cópias de chunk/payload.
        self.assertLess(build_peak, 2.5 * len(data))
        self.assertEqual(len(out), 4198000)

        with tempfile.TemporaryDirectory() as tmp:
            tracemalloc.start()
            try:
                path = write_container(
                    Path(tmp) / "m.hpsi", tensors, block_size=65536)
                _, write_peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            # write_container faz streaming: pico independente do
            # payload (diretório + 4 bytes/bloco), << 1x.
            self.assertLess(write_peak, len(data) // 4)
            self.assertEqual(path.read_bytes(), out)

    def test_bytes_like_variants_unchanged(self) -> None:
        as_bytes = build_container(
            [TensorInput("a", (4,), "u8", b"wxyz")])
        self.assertEqual(
            build_container([TensorInput("a", (4,), "u8", bytearray(b"wxyz"))]),
            as_bytes,
        )
        self.assertEqual(
            build_container(
                [TensorInput("a", (4,), "u8", memoryview(b"wxyz"))]),
            as_bytes,
        )
        # memoryview com formato não-byte mantém semântica bytes(data)
        words = array("H", [0x0201, 0x0403])
        self.assertEqual(
            build_container(
                [TensorInput("a", (4,), "u8", memoryview(words))]),
            build_container(
                [TensorInput("a", (4,), "u8", words.tobytes())]),
        )

    def test_file_size_limit_checked_before_allocating(self) -> None:
        data = bytes(1024 * 1024)
        tensors = [TensorInput("w", (512 * 1024,), "f16", data)]
        tracemalloc.start()
        try:
            with self.assertRaises(WriterInputError):
                build_container(
                    tensors, limits=Limits(max_file_bytes=1024))
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 256 * 1024)


if __name__ == "__main__":
    unittest.main()


class StreamingWriterTests(unittest.TestCase):
    def test_streaming_bit_identical_many_shapes(self):
        cases = [
            ([], 32),
            (SAMPLE, 1),
            (SAMPLE, 7),
            (SAMPLE, 256 * 1024),
            ([TensorInput("a", (1000,), "u8", bytes(range(256)) * 3
                          + bytes(232))], 13),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tensors, block_size) in enumerate(cases):
                path = write_container(
                    Path(tmp) / f"m{i}.hpsi", tensors,
                    block_size=block_size)
                self.assertEqual(
                    path.read_bytes(),
                    build_container(tensors, block_size=block_size))
