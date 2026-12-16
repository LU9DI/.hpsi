"""Inspection CLI: metadata without loading payloads; verify on demand."""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
import tempfile
from pathlib import Path

from . import identity
from .format import DEFAULT_LIMITS, STRICT_LIMITS, HpsiError
from .reader import HpsiReader
from .writer import _fsync_directory, _target_mode

# Default cap on `inspect --json` output (audit M-06): the metadata
# lists every tensor/block, so a hostile-but-valid file near the reader
# limits could otherwise make the CLI emit hundreds of MB. 16 MiB is
# far above any current artifact; --max-json-bytes raises it
# explicitly. Refusing (instead of truncating) keeps stdout either
# valid JSON or empty, and _metadata_json_chunks enforces the cap
# while streaming so refusing does not first materialise the output.
DEFAULT_MAX_JSON_BYTES = 16 * 1024**2


def _positive_int(text: str) -> int:
    # Strict ASCII decimal: int() would also accept "+5", " 5 ", "5_0"
    # and non-ASCII digits, none of which the operator typed as a cap.
    if not text or not text.isascii() or not text.isdigit() or text[0] == "0":
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(text)


def _extract(reader: HpsiReader, tensor: str, output: Path,
             *, force: bool, source: Path | None = None) -> int:
    """Stream one tensor to *output*; refuse to clobber by default.

    Blocks are CRC-verified as they stream (iter_tensor_blocks), so
    a corrupt payload fails mid-write. The tensor therefore streams
    to a temp file in the output directory (fsynced, then published
    by ``os.link`` without ``--force`` -- atomic no-clobber -- or
    ``os.replace`` with it, plus a parent-directory fsync), mirroring
    ``write_container``: before this, ``--force`` truncated the
    existing output first, so a corrupt payload destroyed the
    previous good file and the partial-output cleanup then unlinked
    it, and a hardlinked output silently rewrote every other name
    of the inode. Now any failure leaves the previous output (and
    its other hardlinks) byte-identical and no partial file at the
    destination. The output path is explicit user input -- the
    tensor name never becomes a path. *output* must not be the
    source container itself (same path, ``./`` alias or hardlink);
    ``sign`` already refuses in-place output, extract does too.
    An existing output must be a regular file (symlink/FIFO/device/
    directory refused, never followed or replaced); if it changes
    while the tensor streams, publishing is refused rather than
    clobbering the newer content.
    """
    try:
        descriptor = reader.tensor(tensor)
    except KeyError:
        print(f"error: unknown tensor {tensor!r}", file=sys.stderr)
        return 1

    def snapshot() -> tuple | None:
        try:
            info = os.lstat(output)
        except FileNotFoundError:
            return None
        return (info.st_dev, info.st_ino, info.st_mode,
                info.st_size, info.st_mtime_ns)

    try:
        before = snapshot()
        if before is not None:
            if not stat.S_ISREG(before[2]):
                print(f"error: extract output is not a regular file: "
                      f"{output}", file=sys.stderr)
                return 1
            if not force:
                print(f"error: {output} already exists; "
                      "refusing to overwrite (use --force)",
                      file=sys.stderr)
                return 1
            if source is not None:
                src = os.stat(source)
                if (src.st_dev, src.st_ino) == (before[0], before[1]):
                    print("error: extract output must differ from input",
                          file=sys.stderr)
                    return 1
        # Existing regular output keeps its mode; a new file gets
        # 0o666 & ~umask (writer B-06 policy, shared helper).
        target_mode = _target_mode(output, None)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(output.parent), prefix=".hpsi-extract-",
            suffix=".tmp")
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    published = False
    try:
        os.fchmod(fd, target_mode)
        with os.fdopen(fd, "wb") as handle:
            fd = -1  # ownership passed to handle
            for block in reader.iter_tensor_blocks(tensor):
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
        if snapshot() != before:
            print(f"error: {output} changed during extract; "
                  "refusing to overwrite", file=sys.stderr)
            return 1
        if force:
            os.replace(tmp_name, output)
        else:
            # link() fails if the destination appeared meanwhile:
            # no-clobber stays atomic, unlike check-then-rename.
            os.link(tmp_name, output)
        published = True
        if not force:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass  # output is published; temp litter only
        _fsync_directory(output.parent)
    except (HpsiError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        if fd >= 0:
            os.close(fd)
        if not published:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    print(f"OK: {descriptor.logical_bytes} byte(s) written to {output}")
    return 0


# Provenance key files are small JSON (hybrid public ~2.7 KB b64);
# cap reads so a hostile path cannot make the CLI slurp gigabytes.
_MAX_KEY_FILE_BYTES = 64 * 1024


def _read_key_file(path: str, *, private: bool) -> dict:
    # O_NONBLOCK + fstat on the opened fd: a FIFO/device key path
    # otherwise blocks in open() forever (reader B-07 class), and the
    # private-mode check then applies to the file actually read, not
    # to a path that could be swapped between stat and open.
    flags = (os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
             | getattr(os, "O_CLOEXEC", 0))
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"key file {path} is not a regular file")
        if private and os.name == "posix":
            mode = info.st_mode & 0o777
            if mode & 0o077:
                raise ValueError(
                    f"private key file {path} is group/other accessible "
                    f"(mode {mode:03o}); chmod 600 it first")
        with os.fdopen(fd, "rb") as handle:
            fd = -1  # ownership passed to handle
            raw = handle.read(_MAX_KEY_FILE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_KEY_FILE_BYTES:
        raise ValueError(f"key file {path} exceeds "
                         f"{_MAX_KEY_FILE_BYTES} bytes")
    return identity.strict_json_loads(raw)


def _write_new_file(path: Path, data: bytes, mode: int) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags, mode)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _provenance_command(args) -> int:
    """keygen/sign/verify-provenance; provenance imported lazily so
    the inspection CLI stays stdlib-only without the extra."""
    from . import provenance
    from .provenance import ProvenanceError
    try:
        if args.command == "provenance-keygen":
            private_out, public_out = (Path(args.private_key_out),
                                       Path(args.public_key_out))
            # resolve(): lexical equality misses aliases such as
            # sub/../k.json vs k.json, which would write the private
            # key and then delete it when the public write hits
            # O_EXCL on the same file.
            if private_out.resolve() == public_out.resolve():
                print("error: private/public key paths must differ",
                      file=sys.stderr)
                return 1
            for p in (private_out, public_out):
                if p.exists() or p.is_symlink():
                    print(f"error: {p} already exists; refusing to "
                          "overwrite key material", file=sys.stderr)
                    return 1
            keys = provenance.generate_signing_keys(args.algorithm)
            private_doc = provenance.export_private_keys(keys)
            public_doc = provenance.export_public_keys(
                provenance.public_keys(keys))
            _write_new_file(private_out,
                            json.dumps(private_doc, indent=2).encode()
                            + b"\n", 0o600)
            try:
                _write_new_file(public_out,
                                json.dumps(public_doc, indent=2).encode()
                                + b"\n", 0o644)
            except BaseException:
                private_out.unlink(missing_ok=True)
                raise
            for entry in public_doc["keys"]:
                print(f"{entry['algorithm']} fingerprint "
                      f"{entry['key_fingerprint']}")
            print(f"OK: private keys {private_out} (0600), "
                  f"public keys {public_out}")
            return 0
        if args.command == "sign":
            if Path(args.path).resolve() == Path(args.output).resolve():
                print("error: sign output must differ from input",
                      file=sys.stderr)
                return 1
            # lexists, not exists: a dangling symlink at the output
            # path is still an existing node the writer's rename
            # would silently destroy. The no_clobber publish below
            # covers a destination created after this early check.
            if os.path.lexists(args.output):
                print(f"error: {args.output} already exists; "
                      "refusing to overwrite", file=sys.stderr)
                return 1
            claims = {}
            for item in args.claim or []:
                key, sep, value = item.partition("=")
                if not sep or not key:
                    print(f"error: --claim must be KEY=VALUE, got "
                          f"{item!r}", file=sys.stderr)
                    return 1
                if key in claims:
                    # Never last-wins: a repeated --claim would
                    # silently drop the first signed claim.
                    print(f"error: duplicate --claim key {key!r}",
                          file=sys.stderr)
                    return 1
                claims[key] = value
            keys = provenance.load_private_keys(
                _read_key_file(args.private_key, private=True))
            provenance.sign_container_file(args.path, args.output, keys,
                                           claims=claims or None,
                                           no_clobber=True)
            print(f"OK: signed container written to {args.output}")
            return 0
        # verify-provenance
        trusted = provenance.load_public_keys(
            _read_key_file(args.public_key, private=False))
        manifest = provenance.verify_container_file(args.path, trusted)
        if args.json:
            print(json.dumps(manifest, indent=2, sort_keys=True))
        else:
            print(f"OK: provenance verified "
                  f"({manifest['tensor_count']} tensors, root "
                  f"{manifest['tensors_root_sha512'][:16]}...)")
        return 0
    except (ProvenanceError, HpsiError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _metadata_json_chunks(reader: HpsiReader):
    """Yield ``json.dumps(reader.metadata(), indent=2, sort_keys=True)``
    piece by piece, one descriptor at a time.

    The cap check used to run only after ``metadata()`` built a dict
    per tensor/block *and* ``json.dumps`` built the whole string, so
    a hostile-but-valid file near the reader limits (1M blocks)
    forced hundreds of MB of allocation before the CLI refused the
    output it was never going to print. Streaming lets the caller
    stop at the cap: peak extra memory is the cap itself plus one
    entry, and stdout stays either valid JSON or empty.
    """
    def entry(obj: dict) -> str:
        text = json.dumps(obj, indent=2, sort_keys=True)
        return "\n".join("    " + line for line in text.split("\n"))

    yield '{\n  "blocks": '
    if not reader.blocks:
        yield "[]"
    else:
        yield "[\n"
        for index, block in enumerate(reader.blocks):
            yield entry({
                "id": block.block_id,
                "tensor_id": block.tensor_id,
                "index": block.block_index,
                "logical_offset": block.logical_offset,
                "payload_offset": block.payload_offset,
                "stored_length": block.stored_length,
                "logical_length": block.logical_length,
                "crc32": f"{block.crc32:08x}",
            }) + (",\n" if index + 1 < len(reader.blocks) else "\n")
        yield "  ]"
    yield f',\n  "file_length": {reader.header.file_length}'
    yield ',\n  "format": ' + json.dumps(
        f"{reader.header.major}.{reader.header.minor}")
    yield ',\n  "tensors": '
    if not reader.tensors:
        yield "[]"
    else:
        yield "[\n"
        for index, tensor in enumerate(reader.tensors):
            yield entry({
                "id": tensor.tensor_id,
                "name": tensor.name,
                "shape": list(tensor.shape),
                "dtype": tensor.dtype,
                "codec": tensor.codec,
                "logical_bytes": tensor.logical_bytes,
                "block_count": tensor.block_count,
            }) + (",\n" if index + 1 < len(reader.tensors) else "\n")
        yield "  ]"
    yield "\n}"


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hpsi", description="HPSI container tools")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="print metadata (no payload reads)")
    inspect.add_argument("path")
    inspect.add_argument(
        "--no-follow-symlinks", action="store_true",
        help="refuse a symlinked container path (untrusted path)",
    )
    inspect.add_argument(
        "--strict-limits", action="store_true",
        help="apply STRICT_LIMITS profile (untrusted container)",
    )
    inspect.add_argument("--json", action="store_true", help="emit JSON")
    inspect.add_argument(
        "--max-json-bytes", type=_positive_int,
        default=DEFAULT_MAX_JSON_BYTES,
        help="refuse --json output larger than this many bytes "
             f"(default {DEFAULT_MAX_JSON_BYTES})",
    )
    verify = sub.add_parser("verify", help="verify every block checksum")
    verify.add_argument("path")
    verify.add_argument(
        "--no-follow-symlinks", action="store_true",
        help="refuse a symlinked container path (untrusted path)",
    )
    verify.add_argument(
        "--strict-limits", action="store_true",
        help="apply STRICT_LIMITS profile (untrusted container)",
    )
    extract = sub.add_parser(
        "extract", help="write one tensor's raw bytes to a file")
    extract.add_argument("path")
    extract.add_argument("tensor", help="tensor name")
    extract.add_argument("output", help="output file (must not exist)")
    extract.add_argument(
        "--no-follow-symlinks", action="store_true",
        help="refuse a symlinked container path (untrusted path)",
    )
    extract.add_argument(
        "--strict-limits", action="store_true",
        help="apply STRICT_LIMITS profile (untrusted container)",
    )
    extract.add_argument(
        "--force", action="store_true",
        help="overwrite the output file if it exists",
    )
    keygen = sub.add_parser(
        "provenance-keygen",
        help="generate hybrid Ed25519+ML-DSA-65 provenance keys")
    keygen.add_argument("--private-key-out", required=True)
    keygen.add_argument("--public-key-out", required=True)
    keygen.add_argument("--algorithm", default="ed25519+mldsa65")
    sign = sub.add_parser(
        "sign", help="write a copy with a provenance envelope added")
    sign.add_argument("path")
    sign.add_argument("output")
    sign.add_argument("--private-key", required=True)
    sign.add_argument("--claim", action="append", metavar="KEY=VALUE",
                      help="signed producer claim (repeatable)")
    vprov = sub.add_parser(
        "verify-provenance",
        help="verify provenance against pinned public keys")
    vprov.add_argument("path")
    vprov.add_argument("--public-key", required=True)
    vprov.add_argument("--json", action="store_true",
                       help="emit the verified manifest as JSON")
    args = parser.parse_args(argv)

    if args.command in ("provenance-keygen", "sign", "verify-provenance"):
        return _provenance_command(args)

    try:
        limits = STRICT_LIMITS if args.strict_limits else DEFAULT_LIMITS
        with HpsiReader.open(
                args.path, limits=limits,
                follow_symlinks=not args.no_follow_symlinks) as reader:
            if args.command == "verify":
                count = reader.verify()
                print(f"OK: {count} block(s) verified")
                return 0
            if args.command == "extract":
                return _extract(reader, args.tensor, Path(args.output),
                                force=args.force, source=Path(args.path))
            if args.json:
                parts: list[str] = []
                size = 1  # trailing newline print() adds
                for chunk in _metadata_json_chunks(reader):
                    size += len(chunk.encode("utf-8"))
                    if size > args.max_json_bytes:
                        print(
                            "error: inspect --json output would exceed "
                            f"the {args.max_json_bytes}-byte cap; "
                            "raise it with --max-json-bytes",
                            file=sys.stderr,
                        )
                        return 1
                    parts.append(chunk)
                print("".join(parts))
                return 0
            # Text inspect needs no per-block dicts either: it used
            # to materialise metadata() (a dict per block) only to
            # print len(blocks).
            print(f"format: {reader.header.major}.{reader.header.minor}")
            print(f"file_length: {reader.header.file_length}")
            for tensor in reader.tensors:
                print(
                    f"tensor {tensor.tensor_id}: {tensor.name} "
                    f"shape={list(tensor.shape)} dtype={tensor.dtype} "
                    f"codec={tensor.codec} "
                    f"logical_bytes={tensor.logical_bytes} "
                    f"blocks={tensor.block_count}"
                )
            print(f"blocks: {len(reader.blocks)}")
            return 0
    except BrokenPipeError:
        raise  # main() owns the closed-pipe contract; not an error line
    except (HpsiError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; a closed output pipe is an error, not a crash.

    ``hpsi inspect big.hpsi | head -1`` used to die with a
    ``BrokenPipeError`` traceback (and, for small outputs buffered
    until interpreter shutdown, rc 120 from the failed final flush).
    Flush explicitly inside the guard so both the mid-stream and
    buffered cases surface here, then point stdout/stderr at devnull
    so the shutdown flush cannot re-raise. Returns 1, like every
    other CLI error; the consumer that closed the pipe cannot be
    told more than that.
    """
    def silence() -> int:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, sys.stdout.fileno())
                os.dup2(devnull, sys.stderr.fileno())
            finally:
                os.close(devnull)
        except (OSError, ValueError, AttributeError):
            pass
        return 1

    try:
        rc = _main(argv)
        sys.stdout.flush()
        return rc
    except BrokenPipeError:
        return silence()
    except SystemExit:
        # argparse --help / usage errors print, then raise SystemExit
        # before the flush above; a closed pipe would otherwise fail
        # the shutdown flush (rc 120) instead of reporting cleanly.
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BrokenPipeError:
            return silence()
        raise


if __name__ == "__main__":
    raise SystemExit(main())
