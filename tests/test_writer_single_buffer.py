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
# sha256 da saída atual (formato 0.2, CRC de diretório). Os hashes
# pré-0.2 (ceb5aa49..., 41cf969b..., 0094de56...) são reproduzidos
# exatamente ao rebaixar o header para 0.1 (minor/flags/reserved +
# CRC do header): layout e tamanho inalterados, crescimento zero.
GOLDEN = {
    256 * 1024: "b6412257a17656e1fde0e1088efb5d91682e2c1cd05d6ecd395db4bf12287120",
    16: "ef1e2cdc87a0f072188c0c73a74d08a3d56f8d96f86ae769a0fe7a88fb493ca9",
    7: "a3911aebdb7e315313add2444e9088fdadc3ee8a97938cdda86c53ba6099634e",
}


class SingleBufferWriterTests(unittest.TestCase):
    def test_output_bit_identical_to_previous_implementation(self) -> None:
        for block_size, digest in GOLDEN.items():
            out = build_container(SAMPLE, block_size=block_size)
            self.assertEqual(hashlib.sha256(out).hexdigest(), digest)
        empty = build_container([])
        self.assertEqual(
            hashlib.sha256(empty).hexdigest(),
            "c12521c2eea17241246642e26ca36d705c50173b78439db5e6eb5ce993c50106",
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
