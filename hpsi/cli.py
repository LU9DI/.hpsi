"""Inspection CLI: metadata without loading payloads; verify on demand."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .format import DEFAULT_LIMITS, STRICT_LIMITS, HpsiError
from .reader import HpsiReader

# Default cap on `inspect --json` output (audit M-06): metadata() lists
# every tensor/block, so a hostile-but-valid file near the reader limits
# could otherwise make the CLI emit hundreds of MB. 16 MiB is far above
# any current artifact; --max-json-bytes raises it explicitly. Refusing
# (instead of truncating) keeps stdout either valid JSON or empty.
DEFAULT_MAX_JSON_BYTES = 16 * 1024**2


def _positive_int(text: str) -> int:
    # Strict ASCII decimal: int() would also accept "+5", " 5 ", "5_0"
    # and non-ASCII digits, none of which the operator typed as a cap.
    if not text or not text.isascii() or not text.isdigit() or text[0] == "0":
        raise argparse.ArgumentTypeError("must be a positive integer")
    return int(text)


def _extract(reader: HpsiReader, tensor: str, output: Path,
             *, force: bool) -> int:
    """Stream one tensor to *output*; refuse to clobber by default.

    Blocks are CRC-verified as they stream (iter_tensor_blocks), so
    a corrupt payload fails mid-write; the partial output is removed
    on any error rather than left looking complete. The output path
    is explicit user input -- the tensor name never becomes a path.
    """
    try:
        descriptor = reader.tensor(tensor)
    except KeyError:
        print(f"error: unknown tensor {tensor!r}", file=sys.stderr)
        return 1
    # O_NOFOLLOW: --force must not follow a pre-planted symlink and
    # truncate its target (mirrors the writer/reader symlink policy).
    flags = (os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | (os.O_TRUNC if force else os.O_EXCL))
    try:
        fd = os.open(output, flags, 0o666)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        with os.fdopen(fd, "wb") as handle:
            for block in reader.iter_tensor_blocks(tensor):
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    except (HpsiError, OSError) as exc:
        try:
            output.unlink()
        except OSError:
            pass
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"OK: {descriptor.logical_bytes} byte(s) written to {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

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
                                force=args.force)
            metadata = reader.metadata()
    except (HpsiError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        encoded = json.dumps(metadata, indent=2, sort_keys=True)
        size = len(encoded.encode("utf-8")) + 1  # trailing newline
        if size > args.max_json_bytes:
            print(
                f"error: inspect --json output would be {size} bytes, "
                f"over the {args.max_json_bytes}-byte cap; "
                "raise it with --max-json-bytes",
                file=sys.stderr,
            )
            return 1
        print(encoded)
    else:
        print(f"format: {metadata['format']}")
        print(f"file_length: {metadata['file_length']}")
        for tensor in metadata["tensors"]:
            print(
                f"tensor {tensor['id']}: {tensor['name']} "
                f"shape={tensor['shape']} dtype={tensor['dtype']} "
                f"codec={tensor['codec']} logical_bytes={tensor['logical_bytes']} "
                f"blocks={tensor['block_count']}"
            )
        print(f"blocks: {len(metadata['blocks'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
