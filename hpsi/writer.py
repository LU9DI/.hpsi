"""Deterministic HPSI v0 writer (raw codec only; no quantization)."""

from __future__ import annotations

import os
from array import array
import stat
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

from . import identity
from .format import (
    BLOCK_STRUCT,
    CODEC_RAW,
    DEFAULT_LIMITS,
    DTYPE_IDS,
    FORMAT_MAJOR,
    FLAG_DIRECTORY_CRC32,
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


def _data_view(data: bytes | bytearray | memoryview) -> memoryview:
    """Byte view of *data* without copying when it is already bytes-like.

    A non-byte-format or non-contiguous memoryview keeps the old
    ``bytes(data)`` semantics via a materialised copy (rare path).
    """
    view = memoryview(data)
    if view.format in (None, "B", "b") and view.c_contiguous:
        return view.cast("B")
    return memoryview(bytes(data))


@dataclass(frozen=True)
class _Plan:
    """Validated layout: everything both writers need, no payload copy."""

    ordered: tuple  # (name, shape, dtype, data view) sorted by name
    tensor_meta: tuple  # (first_block, block_count) per ordered tensor
    total_blocks: int
    tensor_dir_length: int
    block_dir_length: int
    block_dir_offset: int
    payload_offset: int
    file_length: int


def _plan_container(
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
    allow_reserved_names: bool = False,
) -> _Plan:
    """Validate inputs and compute the layout arithmetically.

    Every limit is checked here, before any allocation or file
    creation (planning/slicing first is what made a 4 MiB tensor at
    block_size=1 peak at ~623 MB in the pre-B-05 code). Data views
    alias the caller's bytes; nothing is copied.
    """
    # Truthiness is not consent: allow_reserved_names="false"/1 (e.g.
    # a stringly-typed config value) used to claim the reserved
    # namespace silently, defeating R-2a. Same bool gate as
    # follow_symlinks/no_clobber.
    if not isinstance(allow_reserved_names, bool):
        raise TypeError("allow_reserved_names must be a bool")
    # Exact type (round 39): an int subclass with lying comparisons
    # passed the range gate as 0 (raw ZeroDivisionError in planning)
    # and as 10**9 (over MAX_BLOCK_SIZE, accepted).
    if type(block_size) is not int:
        raise WriterInputError("block_size must be an int")
    if not (1 <= block_size <= MAX_BLOCK_SIZE):
        raise WriterInputError(f"block_size {block_size} outside 1..{MAX_BLOCK_SIZE}")
    # Exact type (round 34): a Limits subclass property can return
    # inf caps after __post_init__ validated finite ones.
    if type(limits) is not Limits:
        raise WriterInputError("limits must be a Limits instance")
    # Exact container type (round 38): a list subclass with lying
    # __len__=1 iterated two tensors past a max_tensors=1 cap.
    if type(tensors) not in (list, tuple):
        raise WriterInputError("tensors must be a list/tuple of TensorInput")
    if len(tensors) > limits.max_tensors:
        raise WriterInputError("tensor count exceeds limit")
    normalized: list[tuple[str, tuple[int, ...], str, memoryview]] = []
    for tensor in tensors:
        if type(tensor) is not TensorInput:  # round 34: see provenance
            raise WriterInputError("each tensor must be a TensorInput")
        if not is_valid_tensor_name(tensor.name):
            raise WriterInputError(f"invalid tensor name {tensor.name!r}")
        # Exact type (round 35): a str-subclass dtype with shifting
        # __eq__ passed the membership gate then leaked raw KeyError
        # (or could select a different dtype id) at directory build.
        if type(tensor.dtype) is not str or tensor.dtype not in DTYPE_IDS:
            raise WriterInputError(f"unknown dtype {tensor.dtype!r}")
        if not isinstance(tensor.data, (bytes, bytearray, memoryview)):
            raise WriterInputError(
                f"tensor {tensor.name!r}: data must be bytes-like, "
                f"got {type(tensor.data).__name__}")
        data = _data_view(tensor.data)
        try:
            expected = shape_logical_bytes(tensor.shape, tensor.dtype, limits)
        except Exception as exc:  # normalize to writer input error
            raise WriterInputError(str(exc)) from exc
        if len(data) != expected:
            raise WriterInputError(
                f"tensor {tensor.name!r}: data length {len(data)} "
                f"!= logical bytes {expected} for shape {tensor.shape} {tensor.dtype}"
            )
        normalized.append(
            (tensor.name, tuple(tensor.shape), tensor.dtype, data))
    # R-2 (D-15AC G3): exact whole-message diagnostic, order-invariant
    # (sorted scan, same message for either document order).
    seen = set()
    for name in sorted(t[0] for t in normalized):
        if name in seen:
            raise WriterInputError(identity.duplicate_name_message(name))
        seen.add(name)
    # R-2a closure (G9 plan): reserved names are not claimed silently
    # by ordinary tensors through the public writer; claiming the
    # reserved namespace requires explicit allow_reserved_names=True
    # (internal manifest/envelope paths pass it).
    if not allow_reserved_names:
        for name in sorted(seen & set(identity.RESERVED_NAMES)):
            raise WriterInputError(identity.reserved_name_message(name))

    ordered = tuple(sorted(normalized, key=lambda t: t[0]))

    block_cap = min(limits.max_blocks, U32_MAX)
    total_blocks = 0
    total_bytes = 0
    tensor_meta = []
    for _name, _shape, _dtype, data in ordered:
        block_count = -(-len(data) // block_size)
        tensor_meta.append((total_blocks, block_count))
        total_blocks += block_count
        total_bytes += len(data)
        if total_blocks > block_cap:
            raise WriterInputError("block count exceeds limit")
        if total_bytes > limits.max_file_bytes:
            raise WriterInputError("container exceeds file size limit")

    tensor_dir_length = 4 + sum(
        TENSOR_FIXED_STRUCT.size + len(name.encode("ascii"))
        + len(shape) * 8 + TENSOR_TAIL_STRUCT.size
        for name, shape, _dtype, _data in ordered
    )
    if tensor_dir_length > limits.max_directory_bytes:
        raise WriterInputError("tensor directory exceeds limit")
    block_dir_length = 4 + total_blocks * BLOCK_STRUCT.size
    if block_dir_length > limits.max_directory_bytes:
        raise WriterInputError("block directory exceeds limit")

    block_dir_offset = HEADER_SIZE + tensor_dir_length
    directories_end = block_dir_offset + block_dir_length
    # Only the first payload is alignment-padded; blocks are then
    # contiguous. With no tensors there is no payload and no padding.
    payload_offset = _align(directories_end) if ordered else directories_end
    file_length = payload_offset + total_bytes
    if file_length > limits.max_file_bytes:
        raise WriterInputError("container exceeds file size limit")
    return _Plan(
        ordered=ordered,
        tensor_meta=tuple(tensor_meta),
        total_blocks=total_blocks,
        tensor_dir_length=tensor_dir_length,
        block_dir_length=block_dir_length,
        block_dir_offset=block_dir_offset,
        payload_offset=payload_offset,
        file_length=file_length,
    )


def _header_bytes(plan: _Plan, directory_crc: int) -> bytes:
    # Format 0.2: flag bit 0 set, reserved = directory CRC-32
    # (zero byte growth; pre-0.2 readers fail closed on both fields).
    header = bytearray(HEADER_STRUCT.pack(
        MAGIC, FORMAT_MAJOR, FORMAT_MINOR, FLAG_DIRECTORY_CRC32,
        HEADER_SIZE, HEADER_SIZE, plan.tensor_dir_length,
        plan.block_dir_offset, plan.block_dir_length,
        plan.file_length, 0, directory_crc,
    ))
    struct.pack_into(
        "<I", header, 56, zlib.crc32(bytes(header)) & 0xFFFFFFFF)
    return bytes(header)


def _tensor_dir_bytes(plan: _Plan) -> bytes:
    out = bytearray(struct.pack("<I", len(plan.ordered)))
    for tensor_id, ((name, shape, dtype, data),
                    (first_block, block_count)) in enumerate(
            zip(plan.ordered, plan.tensor_meta)):
        name_bytes = name.encode("ascii")
        out += TENSOR_FIXED_STRUCT.pack(
            tensor_id, len(name_bytes), len(shape),
            DTYPE_IDS[dtype], CODEC_RAW)
        out += name_bytes
        out += struct.pack(f"<{len(shape)}Q", *shape)
        out += TENSOR_TAIL_STRUCT.pack(len(data), first_block, block_count)
    return bytes(out)


def _build_container_buffer(
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
    allow_reserved_names: bool = False,
) -> bytearray:
    """Assemble the container in one preallocated buffer (audit B-05).

    The previous implementation copied every chunk, then the payload,
    then the joined result (~4x the container size at peak). Here the
    layout is planned arithmetically and header/directories/payloads
    are written directly into the single output buffer from
    memoryview slices of the caller's data. Output bytes unchanged.
    """
    plan = _plan_container(tensors, block_size, limits,
                           allow_reserved_names)
    out = bytearray(plan.file_length)  # zero-filled: padding is 0
    out[HEADER_SIZE:HEADER_SIZE + plan.tensor_dir_length] = \
        _tensor_dir_bytes(plan)
    struct.pack_into("<I", out, plan.block_dir_offset, plan.total_blocks)
    block_pos = plan.block_dir_offset + 4
    block_id = 0
    cursor = plan.payload_offset
    for tensor_id, (_name, _shape, _dtype, data) in enumerate(plan.ordered):
        for index, start in enumerate(range(0, len(data), block_size)):
            chunk = data[start : start + block_size]
            out[cursor : cursor + len(chunk)] = chunk
            BLOCK_STRUCT.pack_into(
                out, block_pos, block_id, tensor_id, index, 0, start,
                cursor, len(chunk), len(chunk),
                zlib.crc32(chunk) & 0xFFFFFFFF, CODEC_RAW, 0,
            )
            block_pos += BLOCK_STRUCT.size
            cursor += len(chunk)
            block_id += 1
    view = memoryview(out)
    directory_crc = zlib.crc32(
        view[plan.block_dir_offset:
             plan.block_dir_offset + plan.block_dir_length],
        zlib.crc32(view[HEADER_SIZE:
                        HEADER_SIZE + plan.tensor_dir_length]),
    ) & 0xFFFFFFFF
    out[:HEADER_SIZE] = _header_bytes(plan, directory_crc)
    return out


def _write_container_stream(handle, plan: _Plan, block_size: int) -> None:
    """Write the container without materialising it (B-05, streaming).

    Header and tensor directory go first; payloads stream chunk by
    chunk from the caller's views while their CRCs are collected in a
    compact ``array('I')`` (4 bytes/block); the block directory is
    then written by seeking back. Peak extra memory is the tensor
    directory plus 4 bytes per block, independent of payload size --
    a container near the 16 GiB limit no longer needs 16 GiB of RAM
    on top of the caller's data. Bytes are identical to
    :func:`build_container`.
    """
    tensor_dir = _tensor_dir_bytes(plan)
    handle.write(b"\x00" * HEADER_SIZE)  # placeholder; rewritten below
    handle.write(tensor_dir)
    directories_end = plan.block_dir_offset + plan.block_dir_length
    handle.write(b"\x00" * (plan.payload_offset - directories_end))
    # Placeholder block directory, filled in after payload CRCs known.
    handle.seek(plan.payload_offset)
    crcs = array("I")
    for _name, _shape, _dtype, data in plan.ordered:
        for start in range(0, len(data), block_size):
            chunk = data[start : start + block_size]
            crcs.append(zlib.crc32(chunk) & 0xFFFFFFFF)
            handle.write(chunk)
    handle.seek(plan.block_dir_offset)
    directory_crc = zlib.crc32(tensor_dir)
    count = struct.pack("<I", plan.total_blocks)
    directory_crc = zlib.crc32(count, directory_crc)
    handle.write(count)
    block_id = 0
    cursor = plan.payload_offset
    for tensor_id, (_name, _shape, _dtype, data) in enumerate(plan.ordered):
        for index, start in enumerate(range(0, len(data), block_size)):
            length = min(block_size, len(data) - start)
            record = BLOCK_STRUCT.pack(
                block_id, tensor_id, index, 0, start, cursor,
                length, length, crcs[block_id], CODEC_RAW, 0)
            directory_crc = zlib.crc32(record, directory_crc)
            handle.write(record)
            cursor += length
            block_id += 1
    handle.seek(0)
    handle.write(_header_bytes(plan, directory_crc & 0xFFFFFFFF))
    handle.seek(plan.file_length)


def build_container(
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
    *,
    allow_reserved_names: bool = False,
) -> bytes:
    """Return the deterministic container bytes for *tensors*.

    Tensors are sorted by name; ids are assigned sequentially. Identical
    inputs always produce identical bytes. Reserved names
    (``hpsi.experimental.manifest``, ``hpsi.provenance.envelope``)
    are rejected unless *allow_reserved_names* explicitly claims
    the reserved namespace (R-2a closure).
    """
    return bytes(_build_container_buffer(tensors, block_size, limits,
                                         allow_reserved_names))


def _target_mode(destination: Path, mode: int | None) -> int:
    """Permission bits for the written container (audit B-06).

    An explicit *mode* wins. Otherwise an existing regular destination
    keeps its bits (rewriting must not silently tighten/loosen sharing),
    and a new file gets ``0o666 & ~umask`` like a normal ``open()`` --
    not the ``0o600`` ``mkstemp`` creates the temp file with.
    """
    if mode is not None:
        # Exact type (round 39): a lying-comparison int subclass
        # carried mode 0o1755 past the 0..0o777 gate and fchmod
        # applied the sticky bit the cap exists to refuse.
        if type(mode) is not int:
            raise WriterInputError("mode must be an int or None")
        if not (0 <= mode <= 0o777):
            raise WriterInputError(f"mode {mode:#o} outside 0..0o777")
        return mode
    try:
        existing = os.stat(destination)
    except FileNotFoundError:
        existing = None
    if existing is not None and stat.S_ISREG(existing.st_mode):
        return stat.S_IMODE(existing.st_mode)
    # Reading the umask requires setting it; restore immediately. The
    # window is process-global, so a concurrent thread creating files
    # in between could see umask 0 -- the standard trade-off, kept as
    # short as possible.
    current = os.umask(0)
    os.umask(current)
    return 0o666 & ~current


def _fsync_directory(directory: Path) -> None:
    """fsync *directory* so the rename itself survives a crash (B-06).

    POSIX only: platforms without ``O_DIRECTORY`` (e.g. Windows) skip
    it, and durability of the directory entry is then whatever the OS
    provides. An error here means the container is already in place
    but its durability is unconfirmed, so it propagates.
    """
    flags = getattr(os, "O_DIRECTORY", None)
    if flags is None:
        return
    fd = os.open(directory, os.O_RDONLY | flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_container(
    path: str | Path,
    tensors: list[TensorInput],
    block_size: int = DEFAULT_BLOCK_SIZE,
    limits: Limits = DEFAULT_LIMITS,
    *,
    mode: int | None = None,
    allow_reserved_names: bool = False,
    no_clobber: bool = False,
) -> Path:
    """Write a container atomically (temp file in same directory + rename).

    The temp file is fsynced before the rename and the parent
    directory after it, so neither the bytes nor the name are lost to
    a crash on POSIX. Permission bits follow :func:`_target_mode`:
    explicit *mode*, else the existing destination's bits, else
    ``0o666 & ~umask``. A symlink destination is replaced itself,
    never followed. Reserved names are rejected unless
    *allow_reserved_names* explicitly claims them (R-2a closure).
    With *no_clobber*, any existing destination (regular file,
    symlink -- including dangling -- FIFO, directory) is refused
    before a temp file exists, and publishing uses ``os.link``
    instead of ``os.replace`` so a destination created while the
    container streams is refused atomically, never overwritten;
    callers that promise "refusing to overwrite" (CLI ``sign``)
    need this, a check-then-rename sequence cannot keep that
    promise.
    """
    if not isinstance(no_clobber, bool):
        raise TypeError("no_clobber must be a bool")
    if not isinstance(allow_reserved_names, bool):
        raise TypeError("allow_reserved_names must be a bool")
    destination = Path(path)
    # Refuse an existing non-regular destination (FIFO/device/socket):
    # os.replace would silently destroy that node and put a regular
    # file in its place, unlike the reader/extract/key paths, which
    # all refuse non-regular files. A symlink is exempt: it is
    # replaced itself, never followed (documented above), and a
    # directory already fails in os.replace -- refuse it here too so
    # the error names the real problem before any temp file exists.
    try:
        existing = os.lstat(destination)
    except FileNotFoundError:
        existing = None
    if no_clobber and existing is not None:
        raise WriterInputError(
            f"destination {destination} already exists; "
            "refusing to overwrite")
    if (existing is not None and not stat.S_ISREG(existing.st_mode)
            and not stat.S_ISLNK(existing.st_mode)):
        raise WriterInputError(
            f"destination {destination} exists and is not a regular file")
    target_mode = _target_mode(destination, mode)
    plan = _plan_container(tensors, block_size, limits,
                           allow_reserved_names)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(destination.parent), prefix=".hpsi-tmp-", suffix=".tmp"
    )
    try:
        os.fchmod(fd, target_mode)
        with os.fdopen(fd, "wb") as handle:
            _write_container_stream(handle, plan, block_size)
            handle.flush()
            os.fsync(handle.fileno())
        if no_clobber:
            try:
                # link() fails if the destination appeared meanwhile:
                # no-clobber stays atomic, unlike check-then-rename.
                os.link(tmp_name, destination)
            except FileExistsError as exc:
                raise WriterInputError(
                    f"destination {destination} already exists; "
                    "refusing to overwrite") from exc
            try:
                os.unlink(tmp_name)
            except OSError:
                pass  # destination is published; temp litter only
        else:
            os.replace(tmp_name, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return destination
