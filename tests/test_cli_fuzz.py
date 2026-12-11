import io
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hpsi import HpsiReader, TensorInput, build_container, write_container
from hpsi.format import HpsiError
from tests.test_container import sample_tensors

REPO = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_inspect_json_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", sample_tensors(),
                                   block_size=32)
            out = subprocess.run(
                [sys.executable, "-m", "hpsi", "inspect", "--json", str(path)],
                cwd=REPO, capture_output=True, text=True, check=True,
            )
            metadata = json.loads(out.stdout)
            self.assertEqual(len(metadata["tensors"]), 3)
            out = subprocess.run(
                [sys.executable, "-m", "hpsi", "verify", str(path)],
                cwd=REPO, capture_output=True, text=True, check=True,
            )
            self.assertIn("OK", out.stdout)

    def test_inspect_corrupt_payload_still_works_verify_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", sample_tensors(),
                                   block_size=32)
            data = bytearray(path.read_bytes())
            with HpsiReader.open(path) as reader:
                offset = reader.blocks[0].payload_offset
            data[offset] ^= 0xFF
            path.write_bytes(bytes(data))
            inspect = subprocess.run(
                [sys.executable, "-m", "hpsi", "inspect", str(path)],
                cwd=REPO, capture_output=True, text=True,
            )
            self.assertEqual(inspect.returncode, 0, inspect.stderr)
            verify = subprocess.run(
                [sys.executable, "-m", "hpsi", "verify", str(path)],
                cwd=REPO, capture_output=True, text=True,
            )
            self.assertEqual(verify.returncode, 1)


class FuzzTests(unittest.TestCase):
    def test_seeded_mutations_never_crash_unhandled(self):
        original = build_container(sample_tensors(), block_size=32)
        rng = random.Random(20261208)
        accepted = rejected = 0
        for _ in range(600):
            data = bytearray(original)
            for _ in range(rng.randint(1, 8)):
                data[rng.randrange(len(data))] = rng.randrange(256)
            if rng.random() < 0.2:
                data = data[: rng.randrange(len(data) + 1)]
            try:
                with HpsiReader(io.BytesIO(bytes(data))) as reader:
                    reader.metadata()
                    try:
                        reader.verify()
                    except HpsiError:
                        pass
                accepted += 1
            except HpsiError:
                rejected += 1
            # Any other exception type propagates and fails the test.
        self.assertGreater(rejected, 0)
        self.assertEqual(accepted + rejected, 600)


if __name__ == "__main__":
    unittest.main()


class StructuredFuzzTests(unittest.TestCase):
    """Mutações com CRC do header reparado alcançam caminhos mais
    profundos do parser que mutação de bytes crus (inventário:
    fuzzing de parsers como candidata de robustez)."""

    def _fix_header_crc(self, data: bytearray) -> None:
        import struct
        import zlib

        from hpsi.format import HEADER_CRC_OFFSET

        struct.pack_into("<I", data, HEADER_CRC_OFFSET, 0)
        struct.pack_into(
            "<I", data, HEADER_CRC_OFFSET,
            zlib.crc32(bytes(data[:64])) & 0xFFFFFFFF)

    def test_crc_repaired_mutations_never_crash_unhandled(self):
        original = build_container(sample_tensors(), block_size=32)
        rng = random.Random(20261211)
        accepted = rejected = 0
        for _ in range(1500):
            data = bytearray(original)
            for _ in range(rng.randint(1, 6)):
                data[rng.randrange(len(data))] = rng.randrange(256)
            if rng.random() < 0.7:
                self._fix_header_crc(data)
            if rng.random() < 0.2:
                data = data[: rng.randrange(len(data) + 1)]
            try:
                with HpsiReader(io.BytesIO(bytes(data))) as reader:
                    metadata = reader.metadata()
                    self.assertEqual(
                        len(metadata["tensors"]), len(reader.tensors))
                    for tensor in reader.tensors:
                        total = 0
                        for index in range(tensor.block_count):
                            try:
                                total += len(reader.read_tensor_block(
                                    tensor.name, index))
                            except HpsiError:
                                total = -1
                                break
                        if total >= 0:
                            self.assertEqual(total, tensor.logical_bytes)
                    try:
                        reader.verify()
                    except HpsiError:
                        pass
                accepted += 1
            except HpsiError:
                rejected += 1
        self.assertGreater(rejected, 0)
        self.assertEqual(accepted + rejected, 1500)

    def test_every_truncation_rejected_except_complete(self):
        original = build_container(sample_tensors(), block_size=32)
        for length in range(len(original)):
            with self.assertRaises(HpsiError):
                with HpsiReader(io.BytesIO(original[:length])) as reader:
                    reader.verify()
        with HpsiReader(io.BytesIO(original)) as reader:
            self.assertGreater(reader.verify(), 0)
