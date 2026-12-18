"""Streaming container assembly from on-disk encoded payloads.

After shard-a-shard encode (#170) and the resumable encode checkpoint
(#171, open), encoded per-tensor payloads live as files on disk.  The
existing writer (:func:`hpsi.writer.write_container`) takes every
tensor's bytes in RAM, so assembling a real 7B container would
re-materialize the whole encoded model -- defeating the bounded-
residency encode path.  This opt-in module assembles the same
container directly from payload files:

- each payload is streamed in bounded chunks (``chunk_bytes``,
  1 MiB default); peak payload residency is one chunk, independent of
  tensor/model size, and is reported in the stats;
- an optional per-payload SHA-256 is verified *while* streaming; a
  digest mismatch, a size change mid-read, a duplicate/reserved name
  or any limit breach aborts before publishing -- the destination is
  never created or replaced with a partial container (temp file in
  the destination directory + fsync + atomic rename/link, same
  discipline as the writer);
- output is byte-identical to ``build_container`` for the same
  tensors/block size (asserted in tests), so no format change: raw
  codec blocks, directory CRC-32, deterministic name ordering.

Payloads are opaque bytes here (encoded codes/codebooks staged by the
encode path); shape/dtype describe the stored tensor exactly as in
``TensorInput``.  Nothing is downloaded and no weights are read by
this module beyond the payload files the caller names.  FINAL_GO
BLOCKED; root license remains the owner decision.
"""

from __future__ import annotations

import hashlib
import os
import stat
import struct
import tempfile
import zlib
from array import array
from dataclasses import dataclass
from pathlib import Path

from . import identity
from .format import (
    BLOCK_STRUCT,
    CODEC_RAW,
    DEFAULT_LIMITS,
    DTYPE_IDS,
    FLAG_DIRECTORY_CRC32,
    FORMAT_MAJOR,
    FORMAT_MINOR,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAGIC,
    TENSOR_FIXED_STRUCT,
    TENSOR_TAIL_STRUCT,
    U32_MAX,
    Limits,
    WriterInputError,
    is_valid_tensor_name,
    shape_logical_bytes,
)
from .writer import DEFAULT_BLOCK_SIZE, MAX_BLOCK_SIZE, _fsync_directory, _target_mode

DEFAULT_CHUNK_BYTES = 1024 * 1024
MAX_CHUNK_BYTES = 64 * 1024**2
_ALIGNMENT = 8


@dataclass(frozen=True)
class PayloadSource:
    """One staged payload file to store as a raw tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    path: str | Path
    sha256: str | None = None  # expected hex digest, verified streaming


@dataclass(frozen=True)
class AssemblyStats:
    tensors: int
    blocks: int
    payload_bytes: int
    container_bytes: int
    peak_chunk_bytes: int  # largest payload chunk held in RAM
    digests_verified: int


def _align(value: int) -> int:
    return (value + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT


def _validate(sources, block_size, chunk_bytes, limits):
    if type(block_size) is not int or not (1 <= block_size <= MAX_BLOCK_SIZE):
        raise WriterInputError(f"block_size outside 1..{MAX_BLOCK_SIZE}")
    if type(chunk_bytes) is not int or not (1 <= chunk_bytes <= MAX_CHUNK_BYTES):
        raise WriterInputError(f"chunk_bytes outside 1..{MAX_CHUNK_BYTES}")
    if type(limits) is not Limits:
        raise WriterInputError("limits must be a Limits instance")
    if type(sources) not in (list, tuple):
        raise WriterInputError("sources must be a list/tuple of PayloadSource")
    if len(sources) > limits.max_tensors:
        raise WriterInputError("tensor count exceeds limit")
    rows = []
    for src in sources:
        if type(src) is not PayloadSource:
            raise WriterInputError("each source must be a PayloadSource")
        if not is_valid_tensor_name(src.name):
            raise WriterInputError(f"invalid tensor name {src.name!r}")
        if type(src.dtype) is not str or src.dtype not in DTYPE_IDS:
            raise WriterInputError(f"unknown dtype {src.dtype!r}")
        if src.sha256 is not None and (
                type(src.sha256) is not str or len(src.sha256) != 64
                or any(c not in "0123456789abcdef" for c in src.sha256)):
            raise WriterInputError(f"tensor {src.name!r}: sha256 must be lowercase hex")
        try:
            expected = shape_logical_bytes(src.shape, src.dtype, limits)
        except Exception as exc:
            raise WriterInputError(str(exc)) from exc
        path = Path(src.path)
        try:
            st = os.lstat(path)
        except OSError as exc:
            raise WriterInputError(f"tensor {src.name!r}: cannot stat payload: {exc}") from exc
        # A symlink/FIFO/device payload is refused, never followed:
        # staged payloads are regular files, and following a swapped
        # link would store bytes the digest/name never described.
        if not stat.S_ISREG(st.st_mode):
            raise WriterInputError(f"tensor {src.name!r}: payload is not a regular file")
        if st.st_size != expected:
            raise WriterInputError(
                f"tensor {src.name!r}: payload size {st.st_size} != logical "
                f"bytes {expected} for shape {src.shape} {src.dtype}")
        rows.append((src.name, tuple(src.shape), src.dtype, path, src.sha256, expected))
    seen = set()
    for name in sorted(r[0] for r in rows):
        if name in seen:
            raise WriterInputError(identity.duplicate_name_message(name))
        seen.add(name)
    for name in sorted(seen & set(identity.RESERVED_NAMES)):
        raise WriterInputError(identity.reserved_name_message(name))
    return tuple(sorted(rows, key=lambda r: r[0]))


def assemble_container(destination, sources, block_size=DEFAULT_BLOCK_SIZE,
                       chunk_bytes=DEFAULT_CHUNK_BYTES,
                       limits=DEFAULT_LIMITS, *, mode=None,
                       no_clobber=False) -> AssemblyStats:
    """Assemble a container from payload files, bounded RAM, atomic.

    Byte-identical to ``build_container`` over the same tensors.
    Fail-closed: any validation, digest or size-change error leaves
    the destination untouched (no partial container is published).
    """
    if not isinstance(no_clobber, bool):
        raise TypeError("no_clobber must be a bool")
    dest = Path(destination)
    try:
        existing = os.lstat(dest)
    except FileNotFoundError:
        existing = None
    if no_clobber and existing is not None:
        raise WriterInputError(f"destination {dest} already exists; refusing to overwrite")
    if (existing is not None and not stat.S_ISREG(existing.st_mode)
            and not stat.S_ISLNK(existing.st_mode)):
        raise WriterInputError(f"destination {dest} exists and is not a regular file")
    target_mode = _target_mode(dest, mode)
    ordered = _validate(sources, block_size, chunk_bytes, limits)

    block_cap = min(limits.max_blocks, U32_MAX)
    tensor_meta, total_blocks, payload_bytes = [], 0, 0
    for _n, _s, _d, _p, _h, size in ordered:
        count = -(-size // block_size)
        tensor_meta.append((total_blocks, count))
        total_blocks += count
        payload_bytes += size
        if total_blocks > block_cap:
            raise WriterInputError("block count exceeds limit")
    tensor_dir_length = 4 + sum(
        TENSOR_FIXED_STRUCT.size + len(n.encode("ascii")) + len(s) * 8
        + TENSOR_TAIL_STRUCT.size for n, s, *_ in ordered)
    block_dir_length = 4 + total_blocks * BLOCK_STRUCT.size
    if max(tensor_dir_length, block_dir_length) > limits.max_directory_bytes:
        raise WriterInputError("directory exceeds limit")
    block_dir_offset = HEADER_SIZE + tensor_dir_length
    directories_end = block_dir_offset + block_dir_length
    payload_offset = _align(directories_end) if ordered else directories_end
    file_length = payload_offset + payload_bytes
    if file_length > limits.max_file_bytes:
        raise WriterInputError("container exceeds file size limit")

    tensor_dir = bytearray(struct.pack("<I", len(ordered)))
    for tid, ((name, shape, dtype, _p, _h, size),
              (first, count)) in enumerate(zip(ordered, tensor_meta)):
        nb = name.encode("ascii")
        tensor_dir += TENSOR_FIXED_STRUCT.pack(
            tid, len(nb), len(shape), DTYPE_IDS[dtype], CODEC_RAW)
        tensor_dir += nb
        tensor_dir += struct.pack(f"<{len(shape)}Q", *shape)
        tensor_dir += TENSOR_TAIL_STRUCT.pack(size, first, count)

    fd, tmp_name = tempfile.mkstemp(
        dir=str(dest.parent), prefix=".hpsi-tmp-", suffix=".tmp")
    peak_chunk = 0
    digests = 0
    try:
        os.fchmod(fd, target_mode)
        with os.fdopen(fd, "wb") as handle:
            handle.write(b"\x00" * HEADER_SIZE)
            handle.write(tensor_dir)
            handle.write(b"\x00" * (payload_offset - directories_end))
            handle.seek(payload_offset)
            crcs = array("I")
            for name, _s, _d, path, want_sha, size in ordered:
                digest = hashlib.sha256() if want_sha else None
                remaining, block_crc, block_fill = size, 0, 0
                with open(path, "rb") as payload:
                    while remaining:
                        want = min(chunk_bytes, remaining,
                                   block_size - block_fill)
                        chunk = payload.read(want)
                        if not chunk:
                            raise WriterInputError(
                                f"tensor {name!r}: payload shrank during assembly")
                        peak_chunk = max(peak_chunk, len(chunk))
                        if digest is not None:
                            digest.update(chunk)
                        block_crc = zlib.crc32(chunk, block_crc)
                        block_fill += len(chunk)
                        remaining -= len(chunk)
                        handle.write(chunk)
                        if block_fill == block_size:
                            crcs.append(block_crc & 0xFFFFFFFF)
                            block_crc, block_fill = 0, 0
                    if payload.read(1):
                        raise WriterInputError(
                            f"tensor {name!r}: payload grew during assembly")
                if block_fill:
                    crcs.append(block_crc & 0xFFFFFFFF)
                if digest is not None:
                    if digest.hexdigest() != want_sha:
                        raise WriterInputError(
                            f"tensor {name!r}: payload sha256 mismatch; refusing to publish")
                    digests += 1
            handle.seek(block_dir_offset)
            directory_crc = zlib.crc32(bytes(tensor_dir))
            count_bytes = struct.pack("<I", total_blocks)
            directory_crc = zlib.crc32(count_bytes, directory_crc)
            handle.write(count_bytes)
            block_id, cursor = 0, payload_offset
            for tid, (_n, _s, _d, _p, _h, size) in enumerate(ordered):
                for index, start in enumerate(range(0, size, block_size)):
                    length = min(block_size, size - start)
                    record = BLOCK_STRUCT.pack(
                        block_id, tid, index, 0, start, cursor, length,
                        length, crcs[block_id], CODEC_RAW, 0)
                    directory_crc = zlib.crc32(record, directory_crc)
                    handle.write(record)
                    cursor += length
                    block_id += 1
            header = bytearray(HEADER_STRUCT.pack(
                MAGIC, FORMAT_MAJOR, FORMAT_MINOR, FLAG_DIRECTORY_CRC32,
                HEADER_SIZE, HEADER_SIZE, tensor_dir_length,
                block_dir_offset, block_dir_length, file_length, 0,
                directory_crc & 0xFFFFFFFF))
            struct.pack_into("<I", header, 56,
                             zlib.crc32(bytes(header)) & 0xFFFFFFFF)
            handle.seek(0)
            handle.write(header)
            handle.flush()
            os.fsync(handle.fileno())
        if no_clobber:
            try:
                os.link(tmp_name, dest)
            except FileExistsError as exc:
                raise WriterInputError(
                    f"destination {dest} already exists; refusing to overwrite") from exc
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        else:
            os.replace(tmp_name, dest)
        _fsync_directory(dest.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return AssemblyStats(len(ordered), total_blocks, payload_bytes,
                         file_length, peak_chunk, digests)
