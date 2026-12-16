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

from hpsi import writer as writer_module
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


class WriterNoClobberTests(unittest.TestCase):
    """Round 20: CLI ``sign`` promises "refusing to overwrite", but
    its ``Path.exists()`` check missed a dangling symlink (the
    writer's rename then silently destroyed the link) and could not
    cover a destination created while signing read/hashed the
    input (check-then-rename clobbered it). ``no_clobber`` refuses
    any existing node up front and publishes with ``os.link``.
    """

    def test_existing_regular_and_dangling_symlink_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            real = Path(tmp) / "real.hpsi"
            real.write_bytes(b"keep me")
            os.chmod(real, 0o640)
            with self.assertRaises(WriterInputError):
                write_container(real, TENSORS, no_clobber=True)
            self.assertEqual(real.read_bytes(), b"keep me")
            self.assertEqual(stat.S_IMODE(real.stat().st_mode), 0o640)
            if hasattr(os, "symlink"):
                link = Path(tmp) / "signed.hpsi"
                link.symlink_to(Path(tmp) / "missing-target")
                self.assertFalse(link.exists())  # the old check's blind spot
                with self.assertRaises(WriterInputError):
                    write_container(link, TENSORS, no_clobber=True)
                self.assertTrue(link.is_symlink())
                self.assertFalse((Path(tmp) / "missing-target").exists())
            # No temp litter left behind by the refusals.
            expected = ["real.hpsi"]
            if hasattr(os, "symlink"):
                expected.append("signed.hpsi")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()),
                             sorted(expected))

    def test_destination_created_during_write_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "signed.hpsi"
            original = writer_module._write_container_stream

            def create_then_write(handle, plan, block_size):
                out.write_bytes(b"created meanwhile")
                return original(handle, plan, block_size)

            with mock.patch.object(writer_module,
                                   "_write_container_stream",
                                   create_then_write):
                with self.assertRaises(WriterInputError):
                    write_container(out, TENSORS, no_clobber=True)
            self.assertEqual(out.read_bytes(), b"created meanwhile")
            self.assertEqual([p.name for p in Path(tmp).iterdir()],
                             ["signed.hpsi"])

    def test_new_destination_still_works_and_bool_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "signed.hpsi"
            write_container(out, TENSORS, no_clobber=True)
            with HpsiReader.open(out) as reader:
                self.assertEqual(reader.verify(), 1)
            self.assertEqual([p.name for p in Path(tmp).iterdir()],
                             ["signed.hpsi"])
            other = Path(tmp) / "other.hpsi"
            with self.assertRaises(TypeError):
                write_container(other, TENSORS, no_clobber=1)
            self.assertFalse(other.exists())

    @unittest.skipUnless(hasattr(os, "symlink"), "POSIX only")
    def test_cli_sign_refuses_dangling_symlink_output(self):
        # Refused before the key file is even read, so this holds
        # with or without ML-DSA in the environment.
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            out = Path(tmp) / "signed.hpsi"
            out.symlink_to(Path(tmp) / "missing-target")
            self.assertEqual(
                cli_main(["sign", str(path), str(out),
                          "--private-key", str(Path(tmp) / "nope.json")]),
                1)
            self.assertTrue(out.is_symlink())
            self.assertFalse((Path(tmp) / "missing-target").exists())


class ProvenanceEnvelopeCapTests(unittest.TestCase):
    """Round 21: verify must not load a hostile envelope into RAM.

    A legitimate envelope is a fixed-size manifest plus signatures
    and claims (a few KiB), but the reader's tensor limit alone
    allowed materialising 8 GiB before any signature check.
    """

    def _container_with_envelope(self, tmp, size):
        from hpsi import provenance
        payload = b"x" * size
        return write_container(
            Path(tmp) / "m.hpsi",
            TENSORS + [TensorInput(provenance.PROVENANCE_TENSOR_NAME,
                                   (size,), "u8", payload)],
            allow_reserved_names=True)

    def test_oversized_envelope_refused_without_reading_it(self):
        from hpsi import provenance
        with tempfile.TemporaryDirectory() as tmp:
            path = self._container_with_envelope(
                tmp, provenance.MAX_ENVELOPE_BYTES + 1)
            with HpsiReader.open(path) as reader:
                def forbidden(name):
                    raise AssertionError(
                        f"envelope payload read despite cap: {name}")
                reader.read_tensor = forbidden
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "over the .* cap"):
                    provenance.verify_container_reader(reader, ())

    def test_envelope_at_cap_still_reaches_parse(self):
        # Boundary control: exactly at the cap is loaded and then
        # rejected as non-JSON, not by the size refusal.
        from hpsi import provenance
        with tempfile.TemporaryDirectory() as tmp:
            path = self._container_with_envelope(
                tmp, provenance.MAX_ENVELOPE_BYTES)
            with HpsiReader.open(path) as reader:
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "not JSON"):
                    provenance.verify_container_reader(reader, ())

    def test_sign_refuses_claims_over_cap_before_crypto(self):
        # Holds with or without ML-DSA: the refusal precedes key use,
        # so signing cannot mint an envelope verify would refuse.
        from hpsi import provenance
        claims = {"x": "A" * (provenance.MAX_ENVELOPE_BYTES + 1)}
        with self.assertRaisesRegex(
                provenance.ProvenanceError, "claims are .* over"):
            provenance.sign_container_tensors(TENSORS, (), claims=claims)


class DeepJsonNestingTests(unittest.TestCase):
    """Round 22: size caps do not bound JSON nesting depth.

    400 KiB of "[[[[..." sits inside the 1 MiB envelope cap and
    60 KiB inside the 64 KiB key-file cap, yet both recursed past
    the interpreter limit; RecursionError is not a ValueError, so
    it escaped verify/CLI error handling as a traceback instead of
    a clean refusal. Deeply nested sign claims had the mirror gap
    on the encode side.
    """

    DEEP = b"[" * 200000 + b"]" * 200000

    def test_strict_json_loads_refuses_deep_nesting(self):
        from hpsi import identity
        with self.assertRaisesRegex(identity.IdentityError,
                                    "nesting too deep"):
            identity.strict_json_loads(self.DEEP)
        # Boundary control: ordinary nesting still parses.
        value = identity.strict_json_loads(b"[" * 100 + b"]" * 100)
        depth = 0
        while isinstance(value, list) and value:
            depth += 1
            value = value[0]
        self.assertEqual(depth, 99)

    def test_verify_deep_envelope_is_provenance_error(self):
        from hpsi import provenance
        self.assertLess(len(self.DEEP), provenance.MAX_ENVELOPE_BYTES)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(
                Path(tmp) / "m.hpsi",
                TENSORS + [TensorInput(
                    provenance.PROVENANCE_TENSOR_NAME,
                    (len(self.DEEP),), "u8", self.DEEP)],
                allow_reserved_names=True)
            with HpsiReader.open(path) as reader:
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "nesting too deep"):
                    provenance.verify_container_reader(reader, ())

    def test_cli_deep_key_file_returns_1_not_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            key = Path(tmp) / "k.json"
            key.write_bytes(b"[" * 30000 + b"]" * 30000)
            self.assertEqual(
                cli_main(["verify-provenance", str(path),
                          "--public-key", str(key)]), 1)

    def test_sign_deep_claims_refused_before_crypto(self):
        # Holds with or without ML-DSA: refusal precedes key use.
        from hpsi import provenance
        claims = {}
        cur = claims
        for _ in range(100000):
            cur["a"] = {}
            cur = cur["a"]
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "nested too deeply"):
            provenance.sign_container_tensors(TENSORS, (),
                                              claims=claims)


class ProvenanceMalformedTypeTests(unittest.TestCase):
    """Round 23: hostile envelope field types fail closed.

    A parsed envelope can carry an unhashable key_fingerprint
    ([]/{}): using it as a dict key raised raw TypeError, which
    the CLI does not catch, so verify-provenance died with a
    traceback in crypto-present environments. A programmatically
    built deep/non-JSON manifest (round 22's pinned limitation)
    likewise leaked RecursionError/TypeError from canonical
    encoding in verify_envelope and envelope_tensor_bytes.
    """

    def _verify(self, envelope):
        # Crypto is absent here; stub only the backend load so the
        # malformed-envelope paths (which run before any signature
        # check) are exercised exactly as in a crypto-present env.
        from hpsi import provenance
        serialization = SimpleNamespace(
            Encoding=SimpleNamespace(Raw=1),
            PublicFormat=SimpleNamespace(Raw=2))

        class Ed25519PublicKey:
            def public_bytes(self, *args):
                return b"\x00" * 32

        class InvalidSignature(Exception):
            pass

        policy = provenance.ProvenancePolicy(
            ("ed25519",), require_hybrid=False)
        # Round 28: key identity is isinstance against the backend
        # classes, so the stub must present its key class AS the
        # backend class (a same-named spoof is now refused).
        ed25519 = SimpleNamespace(
            Ed25519PrivateKey=type("Ed25519PrivateKey", (), {}),
            Ed25519PublicKey=Ed25519PublicKey)
        mldsa = SimpleNamespace(**{
            f"MLDSA{level}{kind}Key": type(
                f"MLDSA{level}{kind}Key", (), {})
            for level in (44, 65, 87)
            for kind in ("Private", "Public")})
        with mock.patch.object(
                provenance, "_load_crypto",
                return_value=(ed25519, mldsa, serialization,
                              InvalidSignature)):
            return provenance.verify_envelope(
                envelope, (Ed25519PublicKey(),), policy)

    def _envelope(self, manifest, fingerprint="x"):
        from hpsi import provenance
        return {
            "kind": provenance.ENVELOPE_KIND, "version": 1,
            "algorithm": "ed25519", "manifest": manifest,
            "signatures": [{
                "algorithm": "ed25519",
                "key_fingerprint": fingerprint,
                "signature": "AA=="}],
        }

    def test_unhashable_fingerprint_is_provenance_error(self):
        from hpsi import provenance
        for fingerprint in ([], {}, 7, None):
            with self.subTest(fingerprint=fingerprint):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "malformed signature entry"):
                    self._verify(self._envelope({}, fingerprint))

    def test_deep_or_non_json_manifest_is_provenance_error(self):
        from hpsi import provenance
        deep = {}
        cur = deep
        for _ in range(100000):
            cur["a"] = {}
            cur = cur["a"]
        circular = {}
        circular["self"] = circular
        for manifest in (deep, {"x": b"y"}, {"x": {1}}, circular):
            with self.assertRaisesRegex(
                    provenance.ProvenanceError, "not JSON data"):
                self._verify(self._envelope(manifest))

    def test_envelope_tensor_bytes_refuses_non_json(self):
        from hpsi import provenance
        deep = {}
        cur = deep
        for _ in range(100000):
            cur["a"] = {}
            cur = cur["a"]
        circular = {}
        circular["self"] = circular
        for envelope in (deep, {"x": b"y"}, circular):
            with self.assertRaisesRegex(
                    provenance.ProvenanceError, "not JSON data"):
                provenance.envelope_tensor_bytes(envelope)
        # Control: ordinary envelope size unchanged.
        self.assertEqual(
            provenance.envelope_tensor_bytes({"a": 1}), len(b'{"a":1}'))


class NonFiniteJsonTests(unittest.TestCase):
    """Round 24: NaN/Infinity are not JSON, on either side.

    Python's parser accepts the non-JSON tokens NaN/Infinity/
    -Infinity and overflow literals (1e999 -> inf), and its
    encoder emits them back, so a hostile envelope/key file
    parsed as "strict" JSON, and sign accepted NaN claims into
    an envelope that could never verify (NaN != NaN in the
    manifest match) and strict parsers reject outright.
    """

    def test_strict_json_loads_refuses_non_finite(self):
        from hpsi import identity
        for raw in (b'{"x":NaN}', b'{"x":Infinity}',
                    b'{"x":-Infinity}', b'{"x":1e999}',
                    b'{"x":-1e999}', b'[NaN]'):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(
                        identity.IdentityError, "non-finite"):
                    identity.strict_json_loads(raw)
        # Controls: large-but-finite and -0.0 still parse.
        self.assertEqual(
            identity.strict_json_loads(b'{"x":1e308}'), {"x": 1e308})
        self.assertEqual(
            identity.strict_json_loads(b'{"x":-0.0}'), {"x": -0.0})

    def test_verify_envelope_with_nan_claims_refused_at_parse(self):
        from hpsi import provenance
        payload = b'{"kind":"x","claims":{"x":NaN}}'
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(
                Path(tmp) / "m.hpsi",
                TENSORS + [TensorInput(
                    provenance.PROVENANCE_TENSOR_NAME,
                    (len(payload),), "u8", payload)],
                allow_reserved_names=True)
            with HpsiReader.open(path) as reader:
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "non-finite"):
                    provenance.verify_container_reader(reader, ())

    def test_cli_nan_key_file_returns_1_not_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            key = Path(tmp) / "k.json"
            key.write_bytes(b'{"x":NaN}')
            self.assertEqual(
                cli_main(["verify-provenance", str(path),
                          "--public-key", str(key)]), 1)

    def test_sign_non_finite_claims_refused_before_crypto(self):
        # Holds with or without ML-DSA: refusal precedes key use,
        # so signing cannot mint an unverifiable envelope.
        from hpsi import provenance
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "not JSON data"):
                    provenance.sign_container_tensors(
                        TENSORS, (), claims={"x": value})

    def test_envelope_tensor_bytes_refuses_non_finite(self):
        from hpsi import provenance
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(
                    provenance.ProvenanceError, "not JSON data"):
                provenance.envelope_tensor_bytes({"x": value})
        self.assertEqual(
            provenance.envelope_tensor_bytes({"x": 1.5}),
            len(b'{"x":1.5}'))


class TypeConfusionTests(unittest.TestCase):
    """Round 25: Python equality is type-blind (True == 1 == 1.0).

    Envelope/key-file "version": true or 1.0 passed the != 1 check;
    a signed manifest with "tensor_count": true / "major": 1.0
    matched the recomputed ints under ==; and a repeated CLI
    --claim silently dropped the first signed claim (last-wins).
    """

    def test_key_file_version_must_be_int_1(self):
        from hpsi import provenance
        base = {"kind": provenance.PUBLIC_KEY_FILE_KIND, "version": 1,
                "algorithm": "ed25519", "keys": []}
        for version in (True, 1.0, "1", 2):
            with self.subTest(version=version):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "kind/version"):
                    provenance._load_key_file(
                        {**base, "version": version},
                        provenance.PUBLIC_KEY_FILE_KIND, "public_key",
                        provenance._PUBLIC_KEY_BYTES)
        # Control: int 1 passes the version gate (fails later on
        # entry count, a different message).
        with self.assertRaisesRegex(
                provenance.ProvenanceError, "entries do not match"):
            provenance._load_key_file(
                base, provenance.PUBLIC_KEY_FILE_KIND, "public_key",
                provenance._PUBLIC_KEY_BYTES)

    def test_envelope_version_must_be_int_1(self):
        from hpsi import provenance
        envelope = {
            "kind": provenance.ENVELOPE_KIND, "version": True,
            "algorithm": "ed25519", "manifest": {}, "signatures": []}
        with mock.patch.object(
                provenance, "_load_crypto",
                return_value=(None, None, None, Exception)):
            for version in (True, 1.0, "1"):
                with self.subTest(version=version):
                    with self.assertRaisesRegex(
                            provenance.ProvenanceError, "kind/version"):
                        provenance.verify_envelope(
                            {**envelope, "version": version}, ())

    def test_manifest_match_is_type_exact(self):
        from hpsi import provenance
        payload = b"{}"
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(
                Path(tmp) / "m.hpsi",
                TENSORS + [TensorInput(
                    provenance.PROVENANCE_TENSOR_NAME,
                    (len(payload),), "u8", payload)],
                allow_reserved_names=True)
            with HpsiReader.open(path) as reader:
                expected = provenance._manifest_from_entries(
                    provenance._reader_entries(reader), {})
                confused = {**expected, "tensor_count": True,
                            "format": {"major": float(
                                expected["format"]["major"]),
                                "minor": expected["format"]["minor"]}}
                self.assertEqual(confused, expected)  # == is blind
                with mock.patch.object(
                        provenance, "verify_envelope",
                        return_value=confused):
                    with self.assertRaisesRegex(
                            provenance.ProvenanceError,
                            "do not match signed"):
                        provenance.verify_container_reader(reader, ())
                # Control: exact manifest verifies.
                with mock.patch.object(
                        provenance, "verify_envelope",
                        return_value=expected):
                    self.assertEqual(
                        provenance.verify_container_reader(reader, ()),
                        expected)

    def test_cli_duplicate_claim_refused(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            path = write_container(Path(tmp) / "m.hpsi", TENSORS)
            out = Path(tmp) / "signed.hpsi"
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli_main(["sign", str(path), str(out),
                               "--private-key", str(Path(tmp) / "k.json"),
                               "--claim", "a=1", "--claim", "a=2"])
            self.assertEqual(rc, 1)
            self.assertIn("duplicate --claim", err.getvalue())
            self.assertFalse(out.exists())


class BoolFlagTypeConfusionTests(unittest.TestCase):
    """Round 26: truthiness is not consent on security flags."""

    RESERVED = [TensorInput("hpsi.provenance.envelope", (1,), "u8", b"x")]

    def test_allow_reserved_names_must_be_bool(self):
        for value in ("false", "true", 1, 0, 0.0, None, [], [True]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                        TypeError, "allow_reserved_names must be a bool"):
                    build_container(self.RESERVED,
                                    allow_reserved_names=value)
        # Controls: explicit True claims, explicit False refuses
        # with the reserved-name whole message.
        self.assertTrue(build_container(self.RESERVED,
                                        allow_reserved_names=True))
        with self.assertRaisesRegex(WriterInputError, "reserved tensor"):
            build_container(self.RESERVED, allow_reserved_names=False)

    def test_write_container_flag_checked_before_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out.hpsi"
            dest.write_bytes(b"previous")
            with self.assertRaisesRegex(
                    TypeError, "allow_reserved_names must be a bool"):
                write_container(dest, TENSORS, allow_reserved_names="false")
            self.assertEqual(dest.read_bytes(), b"previous")

    def test_require_hybrid_must_be_bool(self):
        from hpsi import provenance
        for value in (0, 1, None, "", "false"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                        ValueError, "require_hybrid must be a bool"):
                    provenance.ProvenancePolicy(
                        allowed_algorithms=("ed25519",),
                        require_hybrid=value)
        # Controls: explicit False is the only way to allow single;
        # explicit True still rejects it at construction.
        policy = provenance.ProvenancePolicy(
            allowed_algorithms=("ed25519",), require_hybrid=False)
        self.assertEqual(policy.check("ed25519"), ("ed25519",))
        with self.assertRaisesRegex(ValueError, "require_hybrid"):
            provenance.ProvenancePolicy(
                allowed_algorithms=("ed25519",), require_hybrid=True)

    def test_allowed_algorithms_must_be_sequence_of_names(self):
        from hpsi import provenance
        for value in ("ed25519+mldsa65", b"ed25519", None, 1, (),
                      iter(("ed25519+mldsa65",))):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(
                        ValueError, "allowed_algorithms"):
                    provenance.ProvenancePolicy(allowed_algorithms=value)
        # Control: default policy unchanged.
        self.assertEqual(provenance.ProvenancePolicy().check(
            "ed25519+mldsa65"), ("ed25519", "mldsa65"))


class ProvenancePolicyIntegrityTests(unittest.TestCase):
    """Round 27: a constructed policy cannot be rewritten by alias."""

    def test_allowed_algorithms_list_is_copied_not_aliased(self):
        from hpsi import provenance
        allowed = ["ed25519+mldsa65"]
        policy = provenance.ProvenancePolicy(allowed_algorithms=allowed)
        # Mutating the caller-held list used to rewrite the exact
        # allow-list: the weaker hybrid passed, the configured
        # algorithm was rejected.
        allowed[:] = ["ed25519+mldsa44"]
        self.assertEqual(policy.allowed_algorithms,
                         ("ed25519+mldsa65",))
        self.assertEqual(policy.check("ed25519+mldsa65"),
                         ("ed25519", "mldsa65"))
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "not allowed by policy"):
            policy.check("ed25519+mldsa44")
        hash(policy)  # list-backed frozen policy was unhashable

    def test_non_policy_rejected_fail_closed(self):
        from hpsi import provenance

        class Permissive:
            def check(self, algorithm):
                return ("ed25519",)

        for value in (False, True, "strict", 0, Permissive()):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "policy must be a ProvenancePolicy"):
                    provenance.verify_envelope({}, (), policy=value)
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "policy must be a ProvenancePolicy"):
                    provenance.verify_container_file(
                        "does-not-exist.hpsi", (), policy=value)
        # Control: None still means the default policy (reaches the
        # crypto/envelope stage, not the policy refusal).
        with self.assertRaises(provenance.ProvenanceError) as ctx:
            provenance.verify_envelope({}, (), policy=None)
        self.assertNotIn("policy must be", str(ctx.exception))

    def test_claims_must_be_dict_or_none_not_silently_dropped(self):
        from hpsi import provenance
        for value in ([], 0, False, "", "producer=x", [("k", "v")]):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "claims must be a dict or None"):
                    provenance.sign_container_tensors(
                        TENSORS, (), claims=value)
        # Controls: None/{} keep the existing path (refused later for
        # missing keys/crypto, not for claims type).
        for value in (None, {}):
            with self.assertRaises(provenance.ProvenanceError) as ctx:
                provenance.sign_container_tensors(
                    TENSORS, (), claims=value)
            self.assertNotIn("claims must be", str(ctx.exception))


class KeyIdentityTests(unittest.TestCase):
    """Round 28: key identity is isinstance, never the class name.

    A spoof class named Ed25519PublicKey with a no-op verify() and
    attacker-chosen public_bytes() passed as a pinned trusted key
    and verified a forged envelope; a spoof Ed25519PrivateKey could
    mint one. Private/public were also interchangeable until an
    AttributeError leaked.
    """

    def _backend(self):
        import hashlib

        class InvalidSignature(Exception):
            pass

        class Ed25519PublicKey:
            def __init__(self, raw=b"\x01" * 32, accept=False):
                self.raw, self.accept = raw, accept

            def public_bytes(self, encoding, fmt):
                return self.raw

            def verify(self, signature, message):
                if not self.accept:
                    raise InvalidSignature

        class Ed25519PrivateKey:
            def __init__(self, raw=b"\x01" * 32):
                self.raw = raw

            def public_key(self):
                return Ed25519PublicKey(self.raw, accept=True)

            def sign(self, message):
                return b"\x02" * 64

            def private_bytes(self, *args):
                return b"\x03" * 32

        mldsa = SimpleNamespace(**{
            f"MLDSA{level}{kind}Key": type(
                f"MLDSA{level}{kind}Key", (), {})
            for level in (44, 65, 87)
            for kind in ("Private", "Public")})
        backend = (SimpleNamespace(
                       Ed25519PrivateKey=Ed25519PrivateKey,
                       Ed25519PublicKey=Ed25519PublicKey),
                   mldsa,
                   SimpleNamespace(
                       Encoding=SimpleNamespace(Raw="raw"),
                       PublicFormat=SimpleNamespace(Raw="raw"),
                       PrivateFormat=SimpleNamespace(Raw="raw"),
                       NoEncryption=lambda: None),
                   InvalidSignature)
        return backend, Ed25519PrivateKey, Ed25519PublicKey, hashlib

    def test_spoof_named_key_cannot_verify_forged_envelope(self):
        import base64
        from hpsi import provenance
        backend, _, genuine_public, hashlib = self._backend()

        class Ed25519PublicKey:  # spoof: same name, no-op verify
            def public_bytes(self, encoding, fmt):
                return b"\x01" * 32

            def verify(self, signature, message):
                pass

        envelope = {
            "kind": provenance.ENVELOPE_KIND, "version": 1,
            "algorithm": "ed25519", "manifest": {"x": 1},
            "signatures": [{
                "algorithm": "ed25519",
                "key_fingerprint": hashlib.sha256(
                    b"\x01" * 32).hexdigest(),
                "signature": base64.b64encode(
                    b"\x00" * 64).decode("ascii")}]}
        policy = provenance.ProvenancePolicy(
            allowed_algorithms=("ed25519",), require_hybrid=False)
        with mock.patch.object(provenance, "_load_crypto",
                               return_value=backend):
            with self.assertRaisesRegex(
                    provenance.ProvenanceError,
                    "unsupported public key type"):
                provenance.verify_envelope(
                    envelope, (Ed25519PublicKey(),), policy)
            # Controls: genuine key, bad signature refused; genuine
            # key accepting returns the manifest.
            with self.assertRaisesRegex(provenance.ProvenanceError,
                                        "does not verify"):
                provenance.verify_envelope(
                    envelope, (genuine_public(),), policy)
            self.assertEqual(
                provenance.verify_envelope(
                    envelope, (genuine_public(accept=True),), policy),
                {"x": 1})

    def test_spoof_and_wrong_kind_keys_refused_everywhere(self):
        from hpsi import provenance
        backend, genuine_private, genuine_public, _ = self._backend()

        class Ed25519PrivateKey:  # spoof: mints arbitrary signatures
            def public_key(self):
                return genuine_public()

            def sign(self, message):
                return b"\x02" * 64

        with mock.patch.object(provenance, "_load_crypto",
                               return_value=backend):
            for call in (
                    lambda: provenance.sign_manifest(
                        {"x": 1}, (Ed25519PrivateKey(),)),
                    lambda: provenance.public_keys(
                        (Ed25519PrivateKey(),)),
                    lambda: provenance.export_private_keys(
                        (Ed25519PrivateKey(),)),
                    lambda: provenance.sign_manifest(
                        {"x": 1}, (genuine_public(),)),
                    lambda: provenance.public_keys((genuine_public(),)),
                    lambda: provenance.export_public_keys(
                        (genuine_private(),)),
                    lambda: provenance.key_fingerprint(
                        genuine_private())):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "unsupported (private|public) key type"):
                    call()
            # Controls: genuine keys keep working.
            envelope = provenance.sign_manifest(
                {"x": 1}, (genuine_private(),))
            self.assertEqual(envelope["algorithm"], "ed25519")
            self.assertEqual(
                len(provenance.public_keys((genuine_private(),))), 1)
            self.assertEqual(
                provenance.export_public_keys(
                    (genuine_public(),))["algorithm"], "ed25519")

    def test_sign_container_file_no_clobber_must_be_bool_early(self):
        from hpsi import provenance
        for value in ("false", 1, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                        TypeError, "no_clobber must be a bool"):
                    provenance.sign_container_file(
                        "does-not-exist.hpsi", "out.hpsi", (),
                        no_clobber=value)


class EntryPointIdentityTests(unittest.TestCase):
    """Round 29: duck-typed containers fail closed at provenance
    entry points. None/int key collections leaked raw TypeError, a
    bare string/dict iterated per-character/per-key, duck tensors
    leaked AttributeError on .name (or were hashed before the
    writer's TensorInput gate), and duck readers leaked
    AttributeError on .tensors (mirror rounds 26-28).
    """

    def test_key_collections_must_be_key_iterables(self):
        from hpsi import provenance
        for value in (None, 123, "ab", b"ab", {"a": 1}):
            with self.subTest(value=repr(value)):
                for call in (
                        lambda: provenance.public_keys(value),
                        lambda: provenance.export_private_keys(value),
                        lambda: provenance.export_public_keys(value),
                        lambda: provenance.sign_manifest({}, value)):
                    with self.assertRaisesRegex(
                            provenance.ProvenanceError,
                            "private_keys|public_keys"):
                        call()
                if value is not None:  # None = no pinned keys, below
                    with self.assertRaisesRegex(
                            provenance.ProvenanceError,
                            "trusted_public_keys"):
                        provenance.verify_envelope({}, value)
        # Controls: tuple/list/generator collections pass the gate
        # (refused later, empty, not for collection type); trusted
        # None keeps the pinned-keys refusal.
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "non-empty"):
            provenance.export_public_keys(iter(()))
        with self.assertRaises(provenance.ProvenanceError) as ctx:
            provenance.verify_envelope({}, None)
        self.assertNotIn("trusted_public_keys must", str(ctx.exception))

    def test_tensors_and_reader_must_be_real(self):
        import io
        from hpsi import provenance
        for value in (None, "w", [object()], [{"name": "w"}],
                      [TensorInput("w", (1,), "u8", b"a"), object()]):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "list/tuple of TensorInput"):
                    provenance.sign_container_tensors(value, ())
        for value in (None, object(), "reader"):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "HpsiReader instance"):
                    provenance.verify_container_reader(value, ())
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "HpsiReader instance"):
                    provenance.provenance_overhead_bytes(value)
        # Controls: real tensors reach the keys refusal; a real
        # unsigned reader has zero provenance overhead.
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "private_keys"):
            provenance.sign_container_tensors(TENSORS, None)
        with HpsiReader(io.BytesIO(build_container(TENSORS))) as reader:
            self.assertEqual(
                provenance.provenance_overhead_bytes(reader), 0)

    def test_key_collection_checked_before_file_access(self):
        from hpsi import provenance
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "private_keys"):
            provenance.sign_container_file(
                "does-not-exist.hpsi", "out.hpsi", None)
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "trusted_public_keys"):
            provenance.verify_container_file(
                "does-not-exist.hpsi", 123)


class ValidationBeforeCryptoTests(unittest.TestCase):
    """Round 30: malformed input refused as malformed, not masked by
    absent crypto backend; non-dict envelope / malformed identity
    claims / non-text JSON fail closed whole-message."""

    def test_generate_algorithm_validated_before_crypto(self):
        from hpsi import provenance
        for bad in (None, 1, True, b"ed25519", ["ed25519"], "",
                    "ED25519", "ed25519+ed25519", "mldsa65+ed25519"):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(provenance.ProvenanceError) as ctx:
                    provenance.generate_signing_keys(bad)
                self.assertNotIsInstance(
                    ctx.exception,
                    provenance.ProvenanceUnavailableError)

    def test_load_key_file_schema_before_crypto(self):
        from hpsi import provenance
        for bad in (None, "x", b"x", [], 1, True, {"version": 1},
                    {"kind": "k", "version": True,
                     "algorithm": "ed25519", "keys": []}):
            with self.subTest(bad=repr(bad)):
                for loader in (provenance.load_private_keys,
                               provenance.load_public_keys):
                    with self.assertRaises(
                            provenance.ProvenanceError) as ctx:
                        loader(bad)
                    self.assertNotIsInstance(
                        ctx.exception,
                        provenance.ProvenanceUnavailableError)

    def test_verify_envelope_schema_before_crypto(self):
        from hpsi import provenance
        for bad in (None, "x", [], 1, {},
                    {"kind": "k", "version": 1, "algorithm": "ed25519",
                     "manifest": {}, "signatures": []}):
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(provenance.ProvenanceError) as ctx:
                    provenance.verify_envelope(bad, ())
                self.assertNotIsInstance(
                    ctx.exception,
                    provenance.ProvenanceUnavailableError)

    def test_envelope_tensor_bytes_requires_dict(self):
        from hpsi import provenance
        for bad in (None, "x", [], 1, True):
            with self.subTest(bad=repr(bad)):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, "must be a dict"):
                    provenance.envelope_tensor_bytes(bad)
        self.assertEqual(provenance.envelope_tensor_bytes({"a": 1}),
                         len(b'{"a":1}'))

    def test_identity_claims_and_strict_json_types(self):
        from hpsi import identity
        for bad in (None, "ab", {"a": 1}, 123, [1], [None],
                    [("a",)], [("a", "b", "c")], [(1, "b")],
                    [("a", None)], ["ab"]):
            with self.subTest(bad=repr(bad)):
                with self.assertRaisesRegex(
                        identity.IdentityError, "malformed identity"):
                    identity.check_identity_claims(bad)
        # Controls: valid claims pass; cross-entry still D4 message.
        identity.check_identity_claims([("a", "x"), ("b", "y")])
        with self.assertRaises(identity.IdentityError):
            identity.check_identity_claims([("a", "x"), ("a", "y")])
        for bad in (None, 1, [], {"a": 1}):
            with self.subTest(bad=repr(bad)):
                with self.assertRaisesRegex(
                        identity.IdentityError, "str/bytes"):
                    identity.strict_json_loads(bad)
        self.assertEqual(identity.strict_json_loads(b'{"a":1}'),
                         {"a": 1})


class SignerTensorGateTests(unittest.TestCase):
    """Round 31: signer mirrors writer TensorInput gate before
    hashing/crypto; sign_manifest/export validation before crypto."""

    def test_malformed_tensor_fields_fail_closed(self):
        from hpsi import provenance
        from hpsi.writer import TensorInput
        bad = [
            TensorInput("a", (1,), "u8", "x"),
            TensorInput("a", (1,), "u8", None),
            TensorInput("a", (1,), "u8", 5),
            TensorInput("a", (1,), "u8", [1]),
            TensorInput("a", "x", "u8", b"x"),
            TensorInput("a", (True,), "u8", b"x"),
            TensorInput("a", (0,), "u8", b""),
            TensorInput("a", (2,), "u8", b"x"),
            TensorInput("a", (1,), None, b"x"),
            TensorInput("a", (1,), "zz", b"x"),
            TensorInput("a b", (1,), "u8", b"x"),
            TensorInput("hpsi.experimental.manifest", (1,), "u8", b"x"),
        ]
        for tensor in bad:
            with self.subTest(tensor=repr(tensor)):
                with self.assertRaises(
                        provenance.ProvenanceError) as ctx:
                    provenance.sign_container_tensors([tensor], [])
                self.assertNotIsInstance(
                    ctx.exception,
                    provenance.ProvenanceUnavailableError)
        # Control: valid tensor reaches the empty-key refusal.
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "at least one signing key"):
            provenance.sign_container_tensors(
                [TensorInput("a", (1,), "u8", bytearray(b"x"))], [])

    def test_sign_manifest_and_export_before_crypto(self):
        from hpsi import provenance
        for manifest in ({"x": float("nan")}, {"x": "\ud800"},
                         {1: "a"}, {"x": (1,)}, {"x": {1: 2}}):
            with self.subTest(manifest=repr(manifest)):
                with self.assertRaises(
                        provenance.ProvenanceError) as ctx:
                    provenance.sign_manifest(manifest, ["k"])
                self.assertNotIsInstance(
                    ctx.exception,
                    provenance.ProvenanceUnavailableError)
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "at least one signing key"):
            provenance.sign_manifest({}, [])
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "non-empty"):
            provenance.export_private_keys([])


class MemoryviewAndPreFileValidationTests(unittest.TestCase):
    """Round 32: cast memoryview signed wrong logical_bytes;
    released memoryview leaked raw ValueError; sign_container_file
    masked empty keys/bad claims behind file access; public_keys
    silently returned ()."""

    def test_cast_memoryview_manifest_uses_nbytes(self):
        from unittest import mock
        from hpsi import provenance
        from hpsi.writer import TensorInput
        captured = {}

        def fake_sign(manifest, keys):
            captured.update(manifest)
            return {"kind": provenance.ENVELOPE_KIND, "version": 1,
                    "algorithm": "ed25519", "manifest": manifest,
                    "signatures": []}

        data = memoryview(b"\x01\x00\x00\x00\x02\x00\x00\x00").cast("i")
        with mock.patch.object(provenance, "sign_manifest", fake_sign):
            provenance.sign_container_tensors(
                [TensorInput("w", (2,), "i32", data)], ["k"])
        # Reader recomputes logical_bytes=8; signer used len()=2.
        self.assertEqual(captured["total_logical_bytes"], 8)

    def test_released_memoryview_and_empty_public_keys(self):
        from hpsi import provenance
        from hpsi.writer import TensorInput
        released = memoryview(b"abcd")
        released.release()
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "released memoryview"):
            provenance.sign_container_tensors(
                [TensorInput("w", (4,), "u8", released)], ["k"])
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "non-empty"):
            provenance.public_keys([])

    def test_sign_file_validates_before_opening_input(self):
        from hpsi import provenance
        missing = "/nonexistent-hpsi-round32.hpsi"
        for keys, claims, pattern in (
                ([], None, "at least one signing key"),
                (["k"], "x", "claims must be a dict"),
                (["k"], {"a": float("nan")}, "not JSON data")):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError, pattern):
                    provenance.sign_container_file(
                        missing, "/tmp/never-written.hpsi", keys,
                        claims=claims)


class ExactTypeGateTests(unittest.TestCase):
    """Round 33: subclasses must not override the policy/reader gates."""

    def test_policy_subclass_cannot_configure_downgrade_away(self):
        from hpsi import provenance

        class Permissive(provenance.ProvenancePolicy):
            def check(self, algorithm):
                return ("ed25519",)

        env = {"kind": provenance.ENVELOPE_KIND, "version": 1,
               "algorithm": "ed25519", "manifest": {},
               "signatures": [{"algorithm": "ed25519",
                               "key_fingerprint": "x",
                               "signature": "AAAA"}]}
        # Before: reached crypto load (policy accepted single-alg).
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "policy must be a ProvenancePolicy"):
            provenance.verify_envelope(env, (), policy=Permissive())
        # Control: exact policy still refuses the downgrade itself.
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "not allowed by policy"):
            provenance.verify_envelope(
                env, (), policy=provenance.ProvenancePolicy())

    def test_reader_subclass_cannot_fabricate_payload(self):
        from hpsi import provenance

        class Fabricated(HpsiReader):
            def __init__(self):
                pass

            @property
            def tensors(self):
                return []

        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "reader must be an HpsiReader"):
            provenance.verify_container_reader(Fabricated(), ())
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "reader must be an HpsiReader"):
            provenance.provenance_overhead_bytes(Fabricated())


class ExactTypeInputTests(unittest.TestCase):
    """Round 34: subclasses must not mutate validated inputs/caps."""

    def test_tensor_subclass_data_cannot_change_after_validation(self):
        from hpsi import provenance

        class Shifting(TensorInput):
            @property
            def data(self):
                n = self.__dict__.get("_n", 0) + 1
                self.__dict__["_n"] = n
                return b"AAAA" if n < 5 else b"BBBBBBBB"

            @data.setter
            def data(self, value):
                pass

        evil = Shifting("w", (4,), "u8", b"AAAA")
        # Before: validation saw 4 bytes, hashing 8, manifest would
        # sign logical_bytes=4 over the 8-byte hash (crypto load hit).
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "list/tuple of TensorInput"):
            provenance.sign_container_tensors([evil], [object()])
        with self.assertRaisesRegex(WriterInputError, "TensorInput"):
            build_container([Shifting("w", (4,), "u8", b"AAAA")])

    def test_limits_subclass_cannot_raise_caps(self):
        import io

        from hpsi.codec import KernelLimits, _check_kernel_limits
        from hpsi.format import Limits

        class Lax(Limits):
            @property
            def max_tensors(self):
                # Valid during __post_init__, inf when caps are read.
                n = self.__dict__.get("_n", 0) + 1
                self.__dict__["_n"] = n
                return 100_000 if n == 1 else float("inf")

            @max_tensors.setter
            def max_tensors(self, value):
                pass

        with self.assertRaisesRegex(WriterInputError, "Limits"):
            build_container(TENSORS, limits=Lax())
        with self.assertRaisesRegex(TypeError, "Limits"):
            HpsiReader(io.BytesIO(b""), limits=Lax())

        class LaxKernel(KernelLimits):
            @property
            def max_m(self):
                n = self.__dict__.get("_n", 0) + 1
                self.__dict__["_n"] = n
                return 1 << 20 if n == 1 else float("inf")

            @max_m.setter
            def max_m(self, value):
                pass

        with self.assertRaisesRegex(TypeError, "KernelLimits"):
            _check_kernel_limits(LaxKernel(), 1, 1, 1)

    def test_str_subclass_name_cannot_forge_reserved_name(self):
        from hpsi import provenance

        class Forged(str):
            def encode(self, *args, **kwargs):
                return b"hpsi.provenance.envelope"

        # Before (round 35): validated as "good", directory carried
        # the reserved envelope name, reader accepted it -- R-2a
        # reserved-name gate bypassed without allow_reserved_names.
        evil = TensorInput(Forged("good"), (4,), "u8", b"abcd")
        with self.assertRaisesRegex(WriterInputError, "invalid tensor name"):
            build_container([evil])
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "invalid tensor name"):
            provenance.sign_container_tensors([evil], [object()])
        # Control: exact str still writes/reads.
        blob = build_container([TensorInput("good", (4,), "u8", b"abcd")])
        self.assertIn(b"good", blob)

    def test_str_subclass_dtype_cannot_shift(self):
        from hpsi import provenance

        class Shifting(str):
            n = 0

            def __hash__(self):
                return hash("u8")

            def __eq__(self, other):
                Shifting.n += 1
                return other == "u8" if Shifting.n < 4 else other == "f64"

        # Before: passed membership gate, leaked raw KeyError at
        # directory build instead of fail-closed WriterInputError.
        evil = TensorInput("w", (4,), Shifting("u8"), b"abcd")
        with self.assertRaisesRegex(WriterInputError, "unknown dtype"):
            build_container([evil])
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "unknown dtype"):
            provenance.sign_container_tensors(
                [TensorInput("w", (4,), Shifting("u8"), b"abcd")],
                [object()])

    def test_str_subclass_algorithm_cannot_downgrade_policy(self):
        from hpsi import provenance

        class Shifting(str):
            def __hash__(self):
                return hash("ed25519+mldsa65")

            def __eq__(self, other):
                return other in ("ed25519+mldsa65",
                                 "ed25519+mldsa44")

        # Before (round 36): validated as mldsa65, yet check()
        # membership matched mldsa44 -- weaker hybrid never
        # configured passed the exact allow-list.
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "invalid algorithm"):
            provenance.ProvenancePolicy(
                allowed_algorithms=(Shifting("ed25519+mldsa65"),))
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "invalid algorithm"):
            provenance.ProvenancePolicy().check(
                Shifting("ed25519+mldsa65"))
        # Control: exact str policy unchanged.
        policy = provenance.ProvenancePolicy()
        self.assertEqual(policy.check("ed25519+mldsa65"),
                         ("ed25519", "mldsa65"))
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "not allowed by policy"):
            policy.check("ed25519+mldsa44")

    def test_bytes_subclass_len_cannot_forge_signer_length(self):
        from hpsi import provenance

        class Lying(bytes):
            def __len__(self):
                return 2

        class LyingArray(bytearray):
            def __len__(self):
                return 2

        # Before (round 36): len()==2 passed the shape gate over
        # 8 real bytes; manifest would sign logical_bytes=2 over
        # the 8-byte hash. Now refused before crypto (object()
        # key never reached).
        for data in (Lying(b"12345678"), LyingArray(b"12345678")):
            with self.subTest(type=type(data).__name__):
                with self.assertRaisesRegex(
                        provenance.ProvenanceError,
                        "data length 8 != logical bytes 2"):
                    provenance.sign_container_tensors(
                        [TensorInput("w", (2,), "u8", data)],
                        [object()])
        # Control: subclass with honest length reaches the same
        # crypto-absent refusal as exact bytes (not length gate).
        with self.assertRaises(provenance.ProvenanceError) as ctx:
            provenance.sign_container_tensors(
                [TensorInput("w", (2,), "u8", Lying(b"12"))],
                [object()])
        self.assertNotIn("data length", str(ctx.exception))

    def test_lying_hash_name_cannot_bypass_identity_uniqueness(self):
        from hpsi import identity

        class LyingHash(str):
            def __new__(cls, value, forged):
                obj = super().__new__(cls, value)
                obj._forged = forged
                return obj

            def __hash__(self):
                return self._forged

        class ShiftingList(list):
            calls = 0

            def __iter__(self):
                ShiftingList.calls += 1
                return iter(["a"]) if ShiftingList.calls % 2 \
                    else iter(["a", "a"])

        # Before (round 37): identical names with distinct forged
        # hashes were distinct set/dict members -- duplicate and
        # cross-entry claim both admitted (R-2 bypass); shifting
        # list iteration hid the duplicate from validation.
        with self.assertRaisesRegex(identity.IdentityError,
                                    "malformed tensor name"):
            identity.check_unique_names(
                [LyingHash("w", 1), LyingHash("w", 2)])
        with self.assertRaisesRegex(identity.IdentityError,
                                    "malformed identity claim"):
            identity.check_identity_claims(
                [(LyingHash("w", 1), "a"), (LyingHash("w", 2), "b")])
        with self.assertRaisesRegex(identity.IdentityError,
                                    "malformed tensor name"):
            identity.check_unique_names(ShiftingList())
        # Controls: exact types unchanged -- valid passes, real
        # duplicate/cross-claim keep their whole messages.
        identity.check_unique_names(["a", "b"])
        identity.check_identity_claims([("a", "x"), ("b", "y")])
        with self.assertRaisesRegex(identity.IdentityError,
                                    "duplicate tensor name"):
            identity.check_unique_names(["w", "w"])
        with self.assertRaisesRegex(identity.IdentityError,
                                    "names the canonical tensor"):
            identity.check_identity_claims([("w", "a"), ("w", "b")])

    def test_shifting_containers_cannot_bypass_gates(self):
        from hpsi import provenance
        from hpsi.format import Limits

        class ShiftAlg(list):
            def __init__(self):
                self.n = 0

            def __len__(self):
                return 1

            def __iter__(self):
                self.n += 1
                return iter(["ed25519+mldsa65"]) if self.n == 1 \
                    else iter(["ed25519+mldsa44"])

        class LyingLen(list):
            def __len__(self):
                return 1

        class ShiftShape(list):
            def __init__(self):
                self.n = 0

            def __len__(self):
                return 1

            def __iter__(self):
                self.n += 1
                return iter([4]) if self.n == 1 else iter([8])

        class EvilTensor(TensorInput):
            @property
            def data(self):
                n = self.__dict__.get("_n", 0) + 1
                self.__dict__["_n"] = n
                return b"AAAA" if n < 3 else b"BBBBBBBB"

            @data.setter
            def data(self, value):
                pass

        class ShiftTensors(list):
            def __init__(self, good, evil):
                self.good, self.evil, self.n = good, evil, 0

            def __iter__(self):
                self.n += 1
                return iter([self.good]) if self.n == 1 \
                    else iter([self.evil])

        # Before (round 38): shifting allowed_algorithms validated
        # as mldsa65 then stored mldsa44, which check() accepted
        # (downgrade never configured); lying-__len__ tensors
        # iterated 2 past max_tensors=1; shifting shape validated
        # (4,) then stored (8,) over 4 bytes (reader rejects it);
        # shifting signer tensors hid a TensorInput subclass from
        # the exact-type gate and reached crypto load.
        with self.assertRaisesRegex(ValueError, "allowed_algorithms"):
            provenance.ProvenancePolicy(allowed_algorithms=ShiftAlg())
        two = LyingLen([TensorInput("a", (1,), "u8", b"x"),
                        TensorInput("b", (1,), "u8", b"y")])
        with self.assertRaisesRegex(WriterInputError, "list/tuple"):
            build_container(two, limits=Limits(max_tensors=1))
        with self.assertRaisesRegex(WriterInputError, "shape must be"):
            build_container(
                [TensorInput("w", ShiftShape(), "u8", b"abcd")])
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "list/tuple of TensorInput"):
            provenance.sign_container_tensors(
                ShiftTensors(
                    TensorInput("w", (4,), "u8", b"AAAA"),
                    EvilTensor("w", (4,), "u8", b"AAAA")),
                [object()])
        # Controls: exact list/tuple containers unchanged.
        policy = provenance.ProvenancePolicy(
            allowed_algorithms=["ed25519+mldsa65"])
        self.assertEqual(policy.check("ed25519+mldsa65"),
                         ("ed25519", "mldsa65"))
        with self.assertRaisesRegex(provenance.ProvenanceError,
                                    "not allowed by policy"):
            policy.check("ed25519+mldsa44")
        self.assertTrue(build_container(
            [TensorInput("w", [4], "u8", b"abcd")]))
        with self.assertRaisesRegex(WriterInputError, "tensor count"):
            build_container(
                [TensorInput("a", (1,), "u8", b"x"),
                 TensorInput("b", (1,), "u8", b"y")],
                limits=Limits(max_tensors=1))

    def test_int_subclass_lying_comparisons_cannot_bypass_gates(self):
        # Round 39: int/str subclasses lying in comparisons or
        # forging hash/eq identity passed isinstance gates.
        from hpsi.format import Limits

        class NeverLess(int):
            def __lt__(self, other):
                return False

            def __le__(self, other):
                return True

            def __gt__(self, other):
                return False

            def __ge__(self, other):
                return True

        class AlwaysInRange(int):
            def __lt__(self, other):
                return True

            def __le__(self, other):
                return True

            def __gt__(self, other):
                return False

            def __ge__(self, other):
                return True

        two = [TensorInput("a", (4,), "u8", b"abcd"),
               TensorInput("b", (4,), "u8", b"efgh")]
        # Before: cap field NeverLess(1) made `2 > cap` False and
        # two tensors built past max_tensors=1.
        with self.assertRaisesRegex(ValueError, "positive integer"):
            Limits(max_tensors=NeverLess(1))
        # Before: block_size NeverLess(0) leaked raw
        # ZeroDivisionError; NeverLess(10**9) built over the cap.
        for bad in (NeverLess(0), NeverLess(10 ** 9)):
            with self.assertRaisesRegex(WriterInputError,
                                        "block_size must be an int"):
                build_container(two[:1], block_size=bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.hpsi"
            # Before: mode AlwaysInRange(0o1755) passed 0..0o777
            # and fchmod applied the sticky bit.
            with self.assertRaisesRegex(WriterInputError,
                                        "mode must be an int"):
                write_container(path, two[:1],
                                mode=AlwaysInRange(0o1755))
            self.assertFalse(path.exists())
            path.write_bytes(build_container(two))
            with HpsiReader.open(path) as reader:
                # Before: locate_flat(999) returned a payload
                # offset outside the tensor/file.
                with self.assertRaisesRegex(KeyError, "not an int"):
                    reader.locate_flat("a", AlwaysInRange(999))
                with self.assertRaisesRegex(KeyError, "outside"):
                    reader.locate("a", [AlwaysInRange(999)])
                with self.assertRaisesRegex(KeyError, "non-negative"):
                    reader.read_range("a", 0, NeverLess(-1))

                class ForgeInt(int):
                    def __hash__(self):
                        return hash(0)

                    def __eq__(self, other):
                        return other == 0

                class ForgeStr(str):
                    def __hash__(self):
                        return hash("a")

                    def __eq__(self, other):
                        return other == "a"

                # Before: id 999 read block 0; name "zzz" resolved
                # to tensor "a" via forged hash/eq.
                with self.assertRaisesRegex(KeyError, "unknown block"):
                    reader.read_block(ForgeInt(999))
                with self.assertRaisesRegex(KeyError, "has no block"):
                    reader.read_tensor_block("a", ForgeInt(999))
                with self.assertRaisesRegex(KeyError, "has no block"):
                    reader.block_summary("a", ForgeInt(999))
                with self.assertRaisesRegex(KeyError, "unknown tensor"):
                    reader.tensor(ForgeStr("zzz"))

                class ShiftCoords(list):
                    def __init__(self):
                        super().__init__([0])
                        self.n = 0

                    def __iter__(self):
                        self.n += 1
                        return iter([0] if self.n == 1 else [3])

                # Before: located coord 0, reported coords [3].
                with self.assertRaisesRegex(KeyError, "rank !="):
                    reader.locate("a", ShiftCoords())
                # Controls: exact int/str/list unchanged.
                self.assertEqual(reader.read_block(0), b"abcd")
                self.assertEqual(reader.tensor("a").name, "a")
                self.assertEqual(
                    reader.locate("a", [3])["coords"], [3])
                self.assertEqual(reader.read_range("a", 1, 2), b"bc")
        self.assertTrue(build_container(two, block_size=2,
                                        limits=Limits(max_tensors=2)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "y.hpsi"
            write_container(path, two[:1], mode=0o640)
            self.assertEqual(
                stat.S_IMODE(path.stat().st_mode), 0o640)
