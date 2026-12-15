"""Audit B-06/B-07: writer durability/permissions, reader regular-file.

Origem: pendências de auditoria registradas em ideias-HPSI.md
(B-06 fsync de diretório/permissão 0600; B-07 symlink/FIFO no reader).
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hpsi import HpsiReader, TensorInput, build_container, write_container
from types import SimpleNamespace

from hpsi.cli import _extract, main as cli_main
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
    def test_extract_refuses_output_that_is_the_input(self):
        # --force onto the container itself (same path, ./ alias or
        # hardlink) must refuse before truncating: small containers
        # were silently replaced by the raw tensor, large ones failed
        # mid-stream and the partial-output cleanup unlinked the input.
        with tempfile.TemporaryDirectory() as tmp:
            data = bytes(i % 251 for i in range(300_000))
            path = write_container(
                Path(tmp) / "m.hpsi",
                [TensorInput("w", (len(data),), "u8", data)],
                block_size=64)
            original = path.read_bytes()
            for out in (path, Path(tmp) / "." / "m.hpsi"):
                self.assertEqual(
                    cli_main(["extract", "--force", str(path), "w",
                              str(out)]), 1)
                self.assertEqual(path.read_bytes(), original)
            # Without --force the same path is refused too (O_EXCL).
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(path)]), 1)
            self.assertEqual(path.read_bytes(), original)
            if hasattr(os, "link"):
                alias = Path(tmp) / "alias.hpsi"
                os.link(path, alias)
                self.assertEqual(
                    cli_main(["extract", "--force", str(path), "w",
                              str(alias)]), 1)
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(alias.read_bytes(), original)
            # A distinct --force target still works.
            out = Path(tmp) / "w.bin"
            out.write_bytes(b"stale")
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(out)]), 0)
            self.assertEqual(out.read_bytes(), data)
            self.assertEqual(path.read_bytes(), original)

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


class CliExtractAtomicTests(unittest.TestCase):
    """Round 19: extract publishes atomically, like write_container.

    Before the fix ``--force`` truncated the existing output before
    streaming, so a corrupt payload destroyed the previous good file
    (the partial-output cleanup then unlinked it), and a hardlinked
    output silently rewrote every other name of the inode.
    """

    def _corrupt(self, tmp: Path) -> Path:
        path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                               block_size=4)
        data = bytearray(path.read_bytes())
        with HpsiReader.open(path) as reader:
            offset = reader.blocks[-1].payload_offset
        data[offset] ^= 0xFF
        path.write_bytes(bytes(data))
        return path

    def test_corrupt_force_preserves_previous_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._corrupt(Path(tmp))
            out = Path(tmp) / "w.bin"
            out.write_bytes(b"PREVIOUS GOOD OUTPUT")
            os.chmod(out, 0o640)
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(out)]), 1)
            self.assertEqual(out.read_bytes(), b"PREVIOUS GOOD OUTPUT")
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o640)
            # No partial file, no temp litter.
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             ["m.hpsi", "w.bin"])

    @unittest.skipUnless(hasattr(os, "link"), "POSIX only")
    def test_force_success_preserves_other_hardlinks_and_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            victim = Path(tmp) / "victim.bin"
            victim.write_bytes(b"keep me")
            out = Path(tmp) / "w.bin"
            os.link(victim, out)
            os.chmod(out, 0o640)
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(out)]), 0)
            self.assertEqual(victim.read_bytes(), b"keep me")
            self.assertEqual(out.read_bytes(), TENSORS[0].data)
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o640)

    def test_output_changed_during_extract_refused(self):
        # A destination created (no --force) or edited (--force)
        # while the tensor streams must not be clobbered at publish.
        class MutatingReader:
            def __init__(self, out: Path, content: bytes):
                self.out, self.content = out, content

            def tensor(self, name):
                return SimpleNamespace(logical_bytes=4)

            def iter_tensor_blocks(self, name):
                self.out.write_bytes(self.content)
                yield b"data"

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "w.bin"
            reader = MutatingReader(out, b"created meanwhile")
            self.assertEqual(_extract(reader, "w", out, force=False), 1)
            self.assertEqual(out.read_bytes(), b"created meanwhile")
            out.write_bytes(b"before")
            reader = MutatingReader(out, b"edited meanwhile!")
            self.assertEqual(_extract(reader, "w", out, force=True), 1)
            self.assertEqual(out.read_bytes(), b"edited meanwhile!")
            self.assertEqual([p.name for p in Path(tmp).iterdir()],
                             ["w.bin"])


@unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX only")
class CliNonRegularPathTests(unittest.TestCase):
    """Round 16: CLI paths must not hang on FIFO/device (B-07 class).

    Before the fix, ``extract --force`` onto a FIFO and a FIFO key
    file (``verify-provenance --public-key`` / ``sign
    --private-key``) blocked in open() forever; the reader already
    refused non-regular input, the CLI surfaces did not.
    """

    def test_extract_force_fifo_and_device_refused_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=4)
            original = path.read_bytes()
            fifo = Path(tmp) / "out.fifo"
            os.mkfifo(fifo)
            self.assertEqual(
                cli_main(["extract", "--force", str(path), "w",
                          str(fifo)]), 1)
            self.assertEqual(
                cli_main(["extract", str(path), "w", str(fifo)]), 1)
            self.assertTrue(fifo.exists())
            if Path("/dev/null").exists():
                self.assertEqual(
                    cli_main(["extract", "--force", str(path), "w",
                              "/dev/null"]), 1)
            self.assertEqual(path.read_bytes(), original)

    def test_fifo_key_files_refused_without_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS,
                                   block_size=4)
            fifo = Path(tmp) / "key.fifo"
            os.mkfifo(fifo)
            os.chmod(fifo, 0o600)
            self.assertEqual(
                cli_main(["verify-provenance", str(path),
                          "--public-key", str(fifo)]), 1)
            out = Path(tmp) / "signed.hpsi"
            self.assertEqual(
                cli_main(["sign", str(path), str(out),
                          "--private-key", str(fifo)]), 1)
            self.assertFalse(out.exists())
            # Control: a regular but invalid key file still fails
            # closed the same way (parse error, not a hang).
            bad = Path(tmp) / "bad.json"
            bad.write_bytes(b"not json")
            self.assertEqual(
                cli_main(["verify-provenance", str(path),
                          "--public-key", str(bad)]), 1)

    def test_keygen_resolved_alias_paths_refused(self):
        # sub/../k.json vs k.json: lexical equality missed the alias,
        # so the private key was written and then deleted when the
        # public write hit O_EXCL on the same file.
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sub").mkdir()
            self.assertEqual(
                cli_main(["provenance-keygen",
                          "--private-key-out",
                          str(Path(tmp) / "sub" / ".." / "k.json"),
                          "--public-key-out",
                          str(Path(tmp) / "k.json")]), 1)
            self.assertFalse((Path(tmp) / "k.json").exists())


@unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX only")
class WriterNonRegularDestinationTests(unittest.TestCase):
    """Round 17: write_container must not destroy a non-regular node.

    Before the fix the atomic rename silently replaced an existing
    FIFO with a regular file (rc 0, FIFO gone); reader/extract/key
    paths already refuse non-regular files.
    """

    def test_fifo_destination_refused_and_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            fifo = Path(tmp) / "out.hpsi"
            os.mkfifo(fifo)
            with self.assertRaises(WriterInputError):
                write_container(fifo, TENSORS)
            self.assertTrue(stat.S_ISFIFO(os.lstat(fifo).st_mode))
            # No temp litter left behind by the refusal.
            self.assertEqual([p.name for p in Path(tmp).iterdir()],
                             ["out.hpsi"])

    def test_directory_destination_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(WriterInputError):
                write_container(tmp, TENSORS)

    def test_regular_and_symlink_destinations_still_work(self):
        # Controls: existing regular file is rewritten in place, and
        # a symlink is replaced itself (never followed), as documented.
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "m.hpsi"
            real.write_bytes(b"old")
            write_container(real, TENSORS)
            with HpsiReader.open(real) as reader:
                self.assertEqual(reader.verify(), 1)
            target = Path(tmp) / "target.hpsi"
            link = Path(tmp) / "link.hpsi"
            link.symlink_to(target)
            write_container(link, TENSORS)
            self.assertFalse(link.is_symlink())
            self.assertFalse(target.exists())


@unittest.skipUnless(hasattr(os, "pipe"), "POSIX only")
class CliBrokenPipeTests(unittest.TestCase):
    """Round 18: closed output pipe must not traceback (pinned in
    round 17). Before the fix `inspect | head` died with a
    BrokenPipeError traceback; small buffered outputs failed the
    shutdown flush with rc 120. Now rc 1, no traceback, either way.
    """

    ROOT = Path(__file__).resolve().parent.parent

    def _run_closed(self, args, *, close_stderr=False):
        read_fd, write_fd = os.pipe()
        os.close(read_fd)  # no reader: first flush gets EPIPE
        try:
            proc = subprocess.Popen(
                [sys.executable, "-m", "hpsi", *args],
                cwd=self.ROOT,
                stdout=subprocess.PIPE if close_stderr else write_fd,
                stderr=write_fd if close_stderr else subprocess.PIPE,
                text=True)
        finally:
            os.close(write_fd)
        out, err = proc.communicate(timeout=60)
        return proc.returncode, out, err

    def test_small_and_large_stdout_and_help(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = write_container(Path(tmp) / "s.hpsi", TENSORS)
            many = write_container(
                Path(tmp) / "many.hpsi",
                [TensorInput(f"t{i:05d}", (4,), "u8", b"abcd")
                 for i in range(3000)])
            for args in (["verify", str(small)],
                         ["inspect", str(many)],
                         ["inspect", "--json", str(many)],
                         ["--help"]):
                with self.subTest(args=args[:1]):
                    rc, _, err = self._run_closed(args)
                    self.assertEqual(rc, 1)
                    self.assertEqual(err, "")

    def test_error_path_with_closed_stderr(self):
        rc, out, _ = self._run_closed(
            ["verify", "/nonexistent/nope.hpsi"], close_stderr=True)
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")

    def test_normal_output_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            small = write_container(Path(tmp) / "s.hpsi", TENSORS)
            proc = subprocess.run(
                [sys.executable, "-m", "hpsi", "verify", str(small)],
                cwd=self.ROOT, capture_output=True, text=True,
                timeout=60)
            self.assertEqual(proc.returncode, 0)
            self.assertIn("OK:", proc.stdout)
