"""HPSI v0 binary format constants, descriptors, limits and errors.

Language-neutral contract: see docs/hpsi_format.md. All integers are
little-endian. This module contains no I/O.
"""

from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass

MAGIC = b"HPSI"
FORMAT_MAJOR = 0
FORMAT_MINOR = 2
# Header flag bit 0 (minor >= 2): the header reserved field holds
# CRC-32(tensor_dir_bytes || block_dir_bytes). Mandatory-feature
# signalling: pre-0.2 readers reject unknown flags / reserved != 0,
# so they fail closed on 0.2 containers instead of misreading them.
FLAG_DIRECTORY_CRC32 = 1
HEADER_SIZE = 64
# magic, major, minor, flags, header_size,
# tensor_dir_offset, tensor_dir_length, block_dir_offset, block_dir_length,
# file_length, header_crc32, reserved
HEADER_STRUCT = struct.Struct("<4sHHIIQQQQQII")
assert HEADER_STRUCT.size == HEADER_SIZE
HEADER_CRC_OFFSET = 56
HEADER_RESERVED_OFFSET = 60


def directory_crc32(tensor_dir: bytes, block_dir: bytes) -> int:
    """CRC-32 over the exact stored directory bytes (tensor, then block)."""
    return zlib.crc32(block_dir, zlib.crc32(tensor_dir)) & 0xFFFFFFFF

# tensor_id, name_len, rank, dtype, codec  (then name bytes, then shape u64s,
# then logical_bytes u64, first_block u32, block_count u32)
TENSOR_FIXED_STRUCT = struct.Struct("<IHBBH")
TENSOR_TAIL_STRUCT = struct.Struct("<QII")

# block_id, tensor_id, block_index, reserved, logical_offset, payload_offset,
# stored_length, logical_length, crc32, codec, flags
BLOCK_STRUCT = struct.Struct("<IIIIQQQQIHH")
assert BLOCK_STRUCT.size == 56

CODEC_RAW = 0
KNOWN_CODECS = frozenset({CODEC_RAW})

DTYPE_SIZES = {
    1: ("u8", 1),
    2: ("i8", 1),
    3: ("f16", 2),
    4: ("f32", 4),
    5: ("i32", 4),
    6: ("i64", 8),
}
DTYPE_IDS = {name: code for code, (name, _size) in DTYPE_SIZES.items()}

# \A/\Z anchors: "$" would also match before a trailing newline,
# letting names like "evil\n" through (log/terminal injection).
NAME_RE = re.compile(r"\A[A-Za-z0-9_.\-]{1,128}\Z")


def is_valid_tensor_name(name: str) -> bool:
    """Name rule for untrusted containers.

    Charset/length per NAME_RE, plus "." and ".." are rejected so a
    tensor name can never act as a path-traversal component if a
    consumer maps names onto filesystem paths.
    """
    # Exact type (round 35): a str subclass can pass validation as
    # "good" yet override encode() to write a reserved name
    # (hpsi.provenance.envelope) into the directory, bypassing the
    # reserved-name gate; reader names are exact str from the file.
    return (type(name) is str and name not in (".", "..")
            and NAME_RE.match(name) is not None)
U32_MAX = 0xFFFFFFFF
U64_MAX = 0xFFFFFFFFFFFFFFFF


class HpsiError(Exception):
    """Base class for all deterministic HPSI format errors."""


class InvalidMagicError(HpsiError):
    pass


class UnsupportedVersionError(HpsiError):
    pass


class TruncatedFileError(HpsiError):
    pass


class CorruptFileError(HpsiError):
    pass


class LimitExceededError(HpsiError):
    pass


class ChecksumError(HpsiError):
    pass


class WriterInputError(HpsiError, ValueError):
    pass


@dataclass(frozen=True)
class Limits:
    """Allocation/validation caps applied before trusting file metadata."""

    max_file_bytes: int = 16 * 1024**3
    max_tensors: int = 100_000
    max_blocks: int = 1_000_000
    max_directory_bytes: int = 64 * 1024**2
    max_block_bytes: int = 64 * 1024**2
    max_tensor_bytes: int = 8 * 1024**3
    max_rank: int = 8
    max_dimension: int = 2**31
    max_name_bytes: int = 128

    def __post_init__(self) -> None:
        # Mirror KernelLimits: a bool/float/inf cap would silently
        # disable or distort the allocation limits these fields enforce.
        for name in ("max_file_bytes", "max_tensors", "max_blocks",
                     "max_directory_bytes", "max_block_bytes",
                     "max_tensor_bytes", "max_rank", "max_dimension",
                     "max_name_bytes"):
            value = getattr(self, name)
            # Exact type (round 39): an int-subclass cap with lying
            # __lt__ passed value < 1 and then made every
            # `actual > cap` check False, disabling the cap
            # (max_tensors=1 built two tensors).
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")


DEFAULT_LIMITS = Limits()

# Opt-in tighter profile for loaders/services that accept containers from
# untrusted sources (audit M-06). DEFAULT_LIMITS is unchanged, so existing
# callers keep accepting exactly what they accepted before; pass
# limits=STRICT_LIMITS to HpsiReader.open()/HpsiReader() to cap the
# directory/descriptor materialisation a hostile-but-valid file can force.
STRICT_LIMITS = Limits(
    max_file_bytes=256 * 1024**2,
    max_tensors=4_096,
    max_blocks=65_536,
    max_directory_bytes=4 * 1024**2,
    max_block_bytes=16 * 1024**2,
    max_tensor_bytes=256 * 1024**2,
)


@dataclass(frozen=True)
class Header:
    major: int
    minor: int
    flags: int
    tensor_dir_offset: int
    tensor_dir_length: int
    block_dir_offset: int
    block_dir_length: int
    file_length: int


@dataclass(frozen=True)
class TensorDescriptor:
    tensor_id: int
    name: str
    shape: tuple[int, ...]
    dtype: str
    codec: int
    logical_bytes: int
    first_block: int
    block_count: int


@dataclass(frozen=True)
class BlockDescriptor:
    block_id: int
    tensor_id: int
    block_index: int
    logical_offset: int
    payload_offset: int
    stored_length: int
    logical_length: int
    crc32: int
    codec: int


def checked_add(a: int, b: int, what: str) -> int:
    result = a + b
    if result > U64_MAX:
        raise CorruptFileError(f"{what} overflows u64")
    return result


def checked_mul(a: int, b: int, what: str) -> int:
    result = a * b
    if result > U64_MAX:
        raise CorruptFileError(f"{what} overflows u64")
    return result


def shape_logical_bytes(shape: tuple[int, ...], dtype: str, limits: Limits) -> int:
    """Validate a shape and return its logical byte length (checked)."""
    # Exact container/dim types (round 38): a list subclass with
    # shifting __iter__ validated shape (4,) here, then the writer's
    # tuple(shape) stored (8,) over 4 logical bytes -- a container
    # the reader itself rejects; an int-subclass dim can likewise
    # lie in comparisons/__index__.
    if type(shape) not in (tuple, list):
        raise CorruptFileError("shape must be a tuple/list of dimensions")
    if not (1 <= len(shape) <= limits.max_rank):
        raise CorruptFileError(f"rank {len(shape)} outside 1..{limits.max_rank}")
    elements = 1
    for dim in shape:
        if type(dim) is not int:
            raise CorruptFileError(f"dimension {dim!r} is not an int")
        if not (1 <= dim <= limits.max_dimension):
            raise CorruptFileError(
                f"dimension {dim} outside 1..{limits.max_dimension}"
            )
        elements = checked_mul(elements, dim, "shape element count")
    if type(dtype) is not str or dtype not in DTYPE_IDS:
        raise CorruptFileError(f"unknown dtype {dtype!r}")
    total = checked_mul(elements, DTYPE_SIZES[DTYPE_IDS[dtype]][1], "logical bytes")
    if total > limits.max_tensor_bytes:
        raise LimitExceededError(
            f"tensor logical bytes {total} exceeds limit {limits.max_tensor_bytes}"
        )
    return total
