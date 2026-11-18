#!/usr/bin/env python3
"""Read and rewrite a HPSI v0.1 container's metadata (P0-4R fixture tooling).

The container integration contract (P0-4Q §14.1) requires that every fixture that
is not produced by the binary itself comes from a versioned script. The negative
cases of the `binding` plane are exactly that kind of fixture: they need a
container whose declaration disagrees with the document in one precise way, and no
production writer will ever emit one.

This module therefore re-encodes a container with a *different* metadata blob,
recomputing every offset that moves, the metadata CRC32C, and the header. Payload
bytes, tensor directory entries and block CRCs are carried over untouched, so the
result differs from the original only where the caller asked.

Layout order is preserved as written by the reference writer:
header (128) | metadata | tensor directory | block directory | payload | integrity,
each region 8-byte aligned with zero padding.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

ALIGN = 8
HEADER_SIZE = 128
TENSOR_ENTRY_SIZE = 128
BLOCK_ENTRY_SIZE = 64
INTEGRITY_ENTRY_SIZE = 32

BLOCK_PAYLOAD_OFFSET = 32
BLOCK_CHECKSUM_INDEX = 56

INTEGRITY_METADATA = 1

# CRC32C (Castagnoli), reflected polynomial 0x82F63B78.
_CRC32C_TABLE: list[int] = []
for _index in range(256):
    _crc = _index
    for _ in range(8):
        _crc = (_crc >> 1) ^ 0x82F63B78 if _crc & 1 else _crc >> 1
    _CRC32C_TABLE.append(_crc)


def crc32c(data: bytes, seed: int = 0) -> int:
    crc = seed ^ 0xFFFFFFFF
    for byte in data:
        crc = _CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


class Container:
    """A parsed container, kept as raw regions so a rewrite stays byte-exact."""

    def __init__(self, raw: bytes) -> None:
        if len(raw) < HEADER_SIZE or raw[:4] != b"HPSI":
            raise ValueError("not an HPSI container")
        (
            self.format_major,
            self.format_minor,
            self.header_size,
            self.flags,
        ) = struct.unpack_from("<HHII", raw, 4)
        (
            self.file_size,
            self.metadata_offset,
            self.metadata_length,
            self.tensor_dir_offset,
            self.tensor_count,
            self.tensor_entry_size,
            self.block_dir_offset,
            self.block_count,
            self.block_entry_size,
            self.payload_offset,
            self.payload_length,
            self.integrity_offset,
            self.integrity_count,
            self.integrity_entry_size,
        ) = struct.unpack_from("<QQQQIIQIIQQQII", raw, 16)
        self.artifact_id = raw[104:120]
        self.raw = raw

        self.metadata_bytes = raw[self.metadata_offset : self.metadata_offset + self.metadata_length]
        self.metadata = json.loads(self.metadata_bytes.decode("utf-8"))

        self.tensor_entries = [
            bytearray(
                raw[
                    self.tensor_dir_offset + index * TENSOR_ENTRY_SIZE :
                    self.tensor_dir_offset + (index + 1) * TENSOR_ENTRY_SIZE
                ]
            )
            for index in range(self.tensor_count)
        ]
        self.block_entries = [
            bytearray(
                raw[
                    self.block_dir_offset + index * BLOCK_ENTRY_SIZE :
                    self.block_dir_offset + (index + 1) * BLOCK_ENTRY_SIZE
                ]
            )
            for index in range(self.block_count)
        ]
        self.payload = raw[self.payload_offset : self.payload_offset + self.payload_length]
        self.integrity_entries = [
            bytearray(
                raw[
                    self.integrity_offset + index * INTEGRITY_ENTRY_SIZE :
                    self.integrity_offset + (index + 1) * INTEGRITY_ENTRY_SIZE
                ]
            )
            for index in range(self.integrity_count)
        ]

    # -- metadata helpers -------------------------------------------------

    def tensor_names(self) -> list[str]:
        return list(self.metadata.get("tensor_names", []))

    def provenance(self) -> list[dict]:
        return self.metadata.get("user", {}).get("source_tensors", [])

    def provenance_entry(self, name: str) -> dict:
        for entry in self.provenance():
            if entry.get("name") == name:
                return entry
        raise KeyError(name)

    # -- encoding ---------------------------------------------------------

    def encode(self) -> bytes:
        metadata = json.dumps(self.metadata, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )

        def align(cursor: int) -> int:
            return (cursor + ALIGN - 1) // ALIGN * ALIGN

        metadata_offset = HEADER_SIZE
        tensor_dir_offset = align(metadata_offset + len(metadata))
        block_dir_offset = tensor_dir_offset + TENSOR_ENTRY_SIZE * self.tensor_count
        payload_offset = align(block_dir_offset + BLOCK_ENTRY_SIZE * self.block_count)
        integrity_offset = align(payload_offset + len(self.payload))
        file_size = integrity_offset + INTEGRITY_ENTRY_SIZE * self.integrity_count

        # Blocks address payload bytes absolutely; every payload byte moved by the
        # same delta, so one addition per block restores the mapping.
        delta = payload_offset - self.payload_offset
        block_entries = []
        for entry in self.block_entries:
            patched = bytearray(entry)
            old = struct.unpack_from("<Q", patched, BLOCK_PAYLOAD_OFFSET)[0]
            struct.pack_into("<Q", patched, BLOCK_PAYLOAD_OFFSET, old + delta)
            block_entries.append(patched)

        integrity_entries = []
        for entry in self.integrity_entries:
            patched = bytearray(entry)
            target_kind = struct.unpack_from("<I", patched, 0)[0]
            if target_kind == INTEGRITY_METADATA:
                digest = crc32c(metadata)
                struct.pack_into("<I", patched, 12, digest)
                patched[16:28] = b"\x00" * 12
            integrity_entries.append(patched)

        out = bytearray()
        out += b"HPSI"
        out += struct.pack("<HHII", self.format_major, self.format_minor, HEADER_SIZE, self.flags)
        out += struct.pack(
            "<QQQQIIQIIQQQII",
            file_size,
            metadata_offset,
            len(metadata),
            tensor_dir_offset,
            self.tensor_count,
            TENSOR_ENTRY_SIZE,
            block_dir_offset,
            self.block_count,
            BLOCK_ENTRY_SIZE,
            payload_offset,
            len(self.payload),
            integrity_offset,
            self.integrity_count,
            INTEGRITY_ENTRY_SIZE if self.integrity_count else 0,
        )
        out += self.artifact_id
        out += b"\x00" * 8
        assert len(out) == HEADER_SIZE, len(out)
        out += metadata
        out += b"\x00" * (tensor_dir_offset - len(out))
        for entry in self.tensor_entries:
            out += entry
        for entry in block_entries:
            out += entry
        out += b"\x00" * (payload_offset - len(out))
        out += self.payload
        out += b"\x00" * (integrity_offset - len(out))
        for entry in integrity_entries:
            out += entry
        assert len(out) == file_size, (len(out), file_size)
        return bytes(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.encode())


def load(path: str | Path) -> Container:
    return Container(Path(path).read_bytes())


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("container")
    parser.add_argument("--metadata-json", help="replace the metadata region with this JSON file")
    parser.add_argument("--output", help="write the rewritten container here")
    parser.add_argument("--dump-metadata", action="store_true")
    args = parser.parse_args(argv)

    container = load(args.container)
    if args.dump_metadata:
        print(json.dumps(container.metadata, indent=1, ensure_ascii=False))
        return 0
    if args.metadata_json:
        container.metadata = json.loads(Path(args.metadata_json).read_text(encoding="utf-8"))
    if not args.output:
        parser.error("--output is required to write")
    container.save(args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
