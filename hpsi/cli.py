"""Inspection CLI: metadata without loading payloads; verify on demand."""

from __future__ import annotations

import argparse
import json
import sys

from .format import HpsiError
from .reader import HpsiReader


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hpsi", description="HPSI container tools")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="print metadata (no payload reads)")
    inspect.add_argument("path")
    inspect.add_argument("--json", action="store_true", help="emit JSON")
    verify = sub.add_parser("verify", help="verify every block checksum")
    verify.add_argument("path")
    args = parser.parse_args(argv)

    try:
        with HpsiReader.open(args.path) as reader:
            if args.command == "verify":
                count = reader.verify()
                print(f"OK: {count} block(s) verified")
                return 0
            metadata = reader.metadata()
    except (HpsiError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(metadata, indent=2, sort_keys=True))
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
