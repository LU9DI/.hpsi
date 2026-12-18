"""Streaming container assembly from on-disk payloads (synthetic).

Regression target: write_container needs every tensor's bytes in RAM,
so assembling a container from staged encode payloads would
re-materialize the whole encoded model, defeating shard encode.
"""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from hpsi import HpsiReader, TensorInput, WriterInputError, build_container
from hpsi.container_assembly import PayloadSource, assemble_container


def stage(root, name, data, shape=None, dtype="u8", sha=True):
    path = Path(root) / (name.replace(".", "_") + ".bin")
    path.write_bytes(data)
    return PayloadSource(name, shape or (len(data),), dtype, path,
                         hashlib.sha256(data).hexdigest() if sha else None)


class TestAssembly(unittest.TestCase):
    def test_byte_identical_to_build_container_and_round_trip(self):
        with tempfile.TemporaryDirectory() as td:
            blobs = {"b.weight": bytes(range(256)) * 40,
                     "a.weight": b"\x07" * 1000}
            sources = [stage(td, n, d) for n, d in blobs.items()]
            dest = Path(td) / "out.hpsi"
            stats = assemble_container(dest, sources, block_size=4096,
                                       chunk_bytes=1024)
            expected = build_container(
                [TensorInput(n, (len(d),), "u8", d) for n, d in blobs.items()],
                block_size=4096)
            self.assertEqual(dest.read_bytes(), expected)
            self.assertLessEqual(stats.peak_chunk_bytes, 1024)
            self.assertEqual(stats.digests_verified, 2)
            self.assertEqual(stats.payload_bytes, sum(map(len, blobs.values())))
            with HpsiReader.open(dest) as reader:
                self.assertEqual(reader.verify(), stats.blocks)
                for name, data in blobs.items():
                    self.assertEqual(reader.read_tensor(name), data)

    def test_196_tensors_bounded_chunk(self):
        with tempfile.TemporaryDirectory() as td:
            sources, total = [], 0
            for i in range(196):  # Qwen2.5-7B tensor count scale
                data = bytes([i % 251]) * (3000 + i)
                total += len(data)
                sources.append(stage(td, f"layer{i}.weight", data))
            dest = Path(td) / "out.hpsi"
            stats = assemble_container(dest, sources, block_size=8192,
                                       chunk_bytes=2048)
            self.assertEqual((stats.tensors, stats.payload_bytes), (196, total))
            self.assertLessEqual(stats.peak_chunk_bytes, 2048)
            self.assertLess(stats.peak_chunk_bytes * 100, total)

    def test_digest_mismatch_refuses_and_publishes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            src = stage(td, "a.weight", b"x" * 5000)
            bad = PayloadSource(src.name, src.shape, src.dtype, src.path,
                                "0" * 64)
            dest = Path(td) / "out.hpsi"
            dest.write_bytes(b"previous")
            with self.assertRaises(WriterInputError):
                assemble_container(dest, [bad], chunk_bytes=512)
            self.assertEqual(dest.read_bytes(), b"previous")
            self.assertEqual([p.name for p in Path(td).iterdir()
                              if p.name.startswith(".hpsi-tmp")], [])

    def test_fail_closed_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            good = stage(td, "a.weight", b"y" * 100)
            dest = Path(td) / "out.hpsi"
            cases = [
                [good, good],  # duplicate name
                [PayloadSource("hpsi.provenance.envelope", (100,), "u8", good.path)],
                [PayloadSource("a.weight", (99,), "u8", good.path)],  # size
                [PayloadSource("a.weight", (100,), "u8", Path(td) / "missing")],
                [PayloadSource("bad name", (100,), "u8", good.path)],
                [PayloadSource("a.weight", (100,), "nope", good.path)],
            ]
            link = Path(td) / "link.bin"
            try:
                os.symlink(good.path, link)
                cases.append([PayloadSource("a.weight", (100,), "u8", link)])
            except OSError:
                pass
            for sources in cases:
                with self.assertRaises(WriterInputError):
                    assemble_container(dest, sources)
                self.assertFalse(dest.exists())

    def test_no_clobber_and_empty(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "out.hpsi"
            stats = assemble_container(dest, [])
            self.assertEqual(dest.read_bytes(), build_container([]))
            self.assertEqual(stats.tensors, 0)
            with self.assertRaises(WriterInputError):
                assemble_container(dest, [], no_clobber=True)


if __name__ == "__main__":
    unittest.main()
