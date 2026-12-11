"""Deterministic HPSI v0 writer (raw codec only; no quantization)."""

from __future__ import annotations

import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from .format import (
    BLOCK_STRUCT,
    CODEC_RAW,
    DEFAULT_LIMITS,
    DTYPE_IDS,
    FORMAT_MAJOR,
    FORMAT_MINOR,
    HEADER_SIZE,
    HEADER_STRUCT,
    MAGIC,
    is_valid_tensor_name,
    TENSOR_FIXED_STRUCT,
    TENSOR_TAIL_STRUCT,
    U32_MAX,
    Limits,
    WriterInputError,
    shape_logical_bytes,
)

DEFAULT_BLOCK_SIZE = 256 * 1024
MAX_BLOCK_SIZE = 64 * 1024**2
ALIGNMENT = 8


@dataclass(frozen=True)
class TensorInput:
    name: str
    shape: tuple[int, ...]
    dtype: str
    data: bytes


def _align(value: int) -> int:
    return (value + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def build_container(
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
) -> bytes:
    """Return the deterministic container bytes for *tensors*.

    Tensors are sorted by name; ids are assigned sequentially. Identical
    inputs always produce identical bytes.
    """
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise WriterInputError("block_size must be an int")
    if not (1 <= block_size <= MAX_BLOCK_SIZE):
        raise WriterInputError(f"block_size {block_size} outside 1..{MAX_BLOCK_SIZE}")
    if not isinstance(limits, Limits):
        raise WriterInputError("limits must be a Limits instance")
    if not isinstance(tensors, (list, tuple)):
        raise WriterInputError("tensors must be a list/tuple of TensorInput")
    if len(tensors) > limits.max_tensors:
        raise WriterInputError("tensor count exceeds limit")
    normalized: list[TensorInput] = []
    for tensor in tensors:
        if not isinstance(tensor, TensorInput):
            raise WriterInputError("each tensor must be a TensorInput")
        if not is_valid_tensor_name(tensor.name):
            raise WriterInputError(f"invalid tensor name {tensor.name!r}")
        if not isinstance(tensor.dtype, str) or tensor.dtype not in DTYPE_IDS:
            raise WriterInputError(f"unknown dtype {tensor.dtype!r}")
        if not isinstance(tensor.data, (bytes, bytearray, memoryview)):
            raise WriterInputError(
                f"tensor {tensor.name!r}: data must be bytes-like, "
                f"got {type(tensor.data).__name__}")
        data = bytes(tensor.data)
        try:
            expected = shape_logical_bytes(tensor.shape, tensor.dtype, limits)
        except Exception as exc:  # normalize to writer input error
            raise WriterInputError(str(exc)) from exc
        if len(data) != expected:
            raise WriterInputError(
                f"tensor {tensor.name!r}: data length {len(data)} "
                f"!= logical bytes {expected} for shape {tensor.shape} {tensor.dtype}"
            )
        normalized.append(TensorInput(
            tensor.name, tuple(tensor.shape), tensor.dtype, data))
    names = [t.name for t in normalized]
    if len(set(names)) != len(names):
        raise WriterInputError("duplicate tensor name")

    ordered = sorted(normalized, key=lambda t: t.name)

    # Check block count and total size arithmetically BEFORE slicing
    # any chunk: planning first would copy every chunk (e.g. a 4 MiB
    # tensor at block_size=1 peaked at ~623 MB) before the limit
    # check could reject the input.
    block_cap = min(limits.max_blocks, U32_MAX)
    total_blocks = 0
    total_bytes = 0
    for tensor in ordered:
        total_blocks += -(-len(tensor.data) // block_size)
        total_bytes += len(tensor.data)
        if total_blocks > block_cap:
            raise WriterInputError("block count exceeds limit")
        if total_bytes > limits.max_file_bytes:
            raise WriterInputError("container exceeds file size limit")

    # Plan blocks.
    block_rows = []  # (tensor_id, index, logical_offset, chunk)
    tensor_meta = []  # (tensor, first_block, block_count)
    for tensor_id, tensor in enumerate(ordered):
        first_block = len(block_rows)
        chunks = [
            tensor.data[start : start + block_size]
            for start in range(0, len(tensor.data), block_size)
        ]
        for index, chunk in enumerate(chunks):
            block_rows.append((tensor_id, index, index * block_size, chunk))
        tensor_meta.append((tensor, first_block, len(chunks)))

    # Tensor directory bytes.
    tensor_dir = bytearray(struct.pack("<I", len(ordered)))
    for tensor_id, (tensor, first_block, block_count) in enumerate(tensor_meta):
        name_bytes = tensor.name.encode("ascii")
        tensor_dir += TENSOR_FIXED_STRUCT.pack(
            tensor_id, len(name_bytes), len(tensor.shape),
            DTYPE_IDS[tensor.dtype], CODEC_RAW,
        )
        tensor_dir += name_bytes
        tensor_dir += struct.pack(f"<{len(tensor.shape)}Q", *tensor.shape)
        tensor_dir += TENSOR_TAIL_STRUCT.pack(
            len(tensor.data), first_block, block_count
        )
    if len(tensor_dir) > limits.max_directory_bytes:
        raise WriterInputError("tensor directory exceeds limit")

    block_dir_length = 4 + len(block_rows) * BLOCK_STRUCT.size
    if block_dir_length > limits.max_directory_bytes:
        raise WriterInputError("block directory exceeds limit")

    tensor_dir_offset = HEADER_SIZE
    block_dir_offset = tensor_dir_offset + len(tensor_dir)
    payload_cursor = _align(block_dir_offset + block_dir_length)

    block_dir = bytearray(struct.pack("<I", len(block_rows)))
    payload = bytearray()
    for block_id, (tensor_id, index, logical_offset, chunk) in enumerate(block_rows):
        padding = payload_cursor - (block_dir_offset + block_dir_length + len(payload))
        payload += b"\x00" * padding
        payload_offset = payload_cursor
        payload += chunk
        payload_cursor += len(chunk)
        block_dir += BLOCK_STRUCT.pack(
            block_id, tensor_id, index, 0, logical_offset, payload_offset,
            len(chunk), len(chunk), zlib.crc32(chunk) & 0xFFFFFFFF, CODEC_RAW, 0,
        )

    file_length = block_dir_offset + block_dir_length + len(payload)
    if file_length > limits.max_file_bytes:
        raise WriterInputError("container exceeds file size limit")

    header = bytearray(
        HEADER_STRUCT.pack(
            MAGIC, FORMAT_MAJOR, FORMAT_MINOR, 0, HEADER_SIZE,
            tensor_dir_offset, len(tensor_dir),
            block_dir_offset, block_dir_length,
            file_length, 0, 0,
        )
    )
    crc = zlib.crc32(bytes(header)) & 0xFFFFFFFF
    struct.pack_into("<I", header, 56, crc)

    return bytes(header) + bytes(tensor_dir) + bytes(block_dir) + bytes(payload)


def write_container(
    path: str | Path,
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
) -> Path:
    """Write a container atomically (temp file in same directory + rename)."""
    data = build_container(tensors, block_size=block_size, limits=limits)
    destination = Path(path)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=".hpsi-tmp-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, destination)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return destination
