"""Audit B-06/B-07: writer durability/permissions, reader regular-file.

Origem: pendências de auditoria registradas em ideias-HPSI.md
(B-06 fsync de diretório/permissão 0600; B-07 symlink/FIFO no reader).
"""

from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hpsi import HpsiReader, TensorInput, build_container, write_container
from hpsi.cli import main as cli_main
from hpsi.format import CorruptFileError, WriterInputError

TENSORS = [TensorInput("w", (4,), "f16", b"\x00\x01" * 4)]


@unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX only")
class ReaderRegularFileTests(unittest.TestCase):
    def test_fifo_rejected_without_blocking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "f.hpsi"
            os.mkfifo(fifo)
            # Before B-07 this open blocked forever (no writer on FIFO).
            with self.assertRaises(CorruptFileError):
                HpsiReader.open(fifo)

    def test_directory_and_device_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(CorruptFileError):
                HpsiReader.open(tmp)
        if Path("/dev/null").exists():
            with self.assertRaises(CorruptFileError):
                HpsiReader.open("/dev/null")

    def test_symlink_followed_by_default_refused_on_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            real = write_container(Path(tmp) / "m.hpsi", TENSORS)
            link = Path(tmp) / "link.hpsi"
            link.symlink_to(real)
            with HpsiReader.open(link) as reader:
                self.assertEqual(len(reader.tensors), 1)
            with self.assertRaises(OSError):
                HpsiReader.open(link, follow_symlinks=False)
            self.assertEqual(cli_main(["verify", str(link)]), 0)
            self.assertEqual(
                cli_main(["verify", "--no-follow-symlinks", str(link)]), 1
            )

    def test_follow_symlinks_must_be_bool(self) -> None:
        with self.assertRaises(TypeError):
            HpsiReader.open("whatever", follow_symlinks=1)  # type: ignore[arg-type]


class WriterModeAndDurabilityTests(unittest.TestCase):
    def _write_with_umask(self, path: Path, umask: int, **kw: object) -> Path:
        old = os.umask(umask)
        try:
            return write_container(path, TENSORS, **kw)  # type: ignore[arg-type]
        finally:
            os.umask(old)

    def test_new_file_mode_follows_umask_not_mkstemp_0600(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = self._write_with_umask(Path(tmp) / "a.hpsi", 0o022)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644)
            q = self._write_with_umask(Path(tmp) / "b.hpsi", 0o077)
            self.assertEqual(stat.S_IMODE(q.stat().st_mode), 0o600)

    def test_existing_destination_mode_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = write_container(Path(tmp) / "m.hpsi", TENSORS)
            os.chmod(p, 0o640)
            self._write_with_umask(p, 0o022)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o640)

    def test_explicit_mode_and_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = write_container(Path(tmp) / "m.hpsi", TENSORS, mode=0o604)
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o604)
            for bad in (0o1000, -1, True, "644"):
                with self.assertRaises(WriterInputError):
                    write_container(Path(tmp) / "x.hpsi", TENSORS, mode=bad)  # type: ignore[arg-type]

    def test_parent_directory_fsynced_after_replace(self) -> None:
        real_fsync = os.fsync
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "hpsi.writer.os.fsync", side_effect=real_fsync
            ) as fsync:
                write_container(Path(tmp) / "m.hpsi", TENSORS)
            # temp file fsync + parent directory fsync (B-06)
            self.assertGreaterEqual(fsync.call_count, 2)

    def test_symlink_destination_replaced_not_followed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.bin"
            target.write_bytes(b"keep me")
            link = Path(tmp) / "m.hpsi"
            link.symlink_to(target)
            write_container(link, TENSORS)
            self.assertEqual(target.read_bytes(), b"keep me")
            self.assertFalse(link.is_symlink())
            self.assertEqual(link.read_bytes(), build_container(TENSORS))

    def test_written_bytes_bit_identical(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = write_container(Path(tmp) / "m.hpsi", TENSORS, block_size=4)
            self.assertEqual(p.read_bytes(), build_container(TENSORS, block_size=4))


if __name__ == "__main__":
    unittest.main()


class CliStrictLimitsTests(unittest.TestCase):
    def test_strict_limits_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            self.assertEqual(
                cli_main(["verify", "--strict-limits", str(path)]), 0)
            self.assertEqual(
                cli_main(["inspect", "--strict-limits", str(path)]), 0)


class CliExtractTests(unittest.TestCase):
    def test_extract_round_trip_and_no_clobber(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=4)
            out = Path(tmp) / "w.bin"
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(out)]), 0)
            self.assertEqual(out.read_bytes(), TENSORS[0].data)
            # Sem --force não sobrescreve
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(out)]), 1)
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(out)]), 0)
            self.assertEqual(
                cli_main(["extract", str(path), "nope",
                          str(Path(tmp) / "x.bin")]), 1)
            self.assertFalse((Path(tmp) / "x.bin").exists())

    def test_extract_corrupt_payload_removes_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=4)
            data = bytearray(path.read_bytes())
            with HpsiReader.open(path) as reader:
                offset = reader.blocks[-1].payload_offset
            data[offset] ^= 0xFF
            path.write_bytes(bytes(data))
            out = Path(tmp) / "w.bin"
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(out)]), 1)
            self.assertFalse(out.exists())
    @unittest.skipUnless(hasattr(os, "symlink"), "POSIX only")
    def test_extract_force_refuses_symlink_output(self):
        # --force must not follow a pre-planted symlink and truncate
        # whatever file it points at.
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=4)
            victim = Path(tmp) / "victim.bin"
            victim.write_bytes(b"keep me")
            out = Path(tmp) / "w.bin"
            out.symlink_to(victim)
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(out)]), 1)
            self.assertEqual(victim.read_bytes(), b"keep me")
