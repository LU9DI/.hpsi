"""Strict HPSI v0 reader.

Opening reads only the header and directories. Payload bytes are read solely
by read_block()/verify(), each block independently, with CRC-32 verified
before bytes are returned. Model files are treated as untrusted input.
"""

from __future__ import annotations

import os
import stat
import struct
import zlib
from pathlib import Path
from typing import BinaryIO

from . import identity
from .format import (
    BLOCK_STRUCT,
    CODEC_RAW,
    DEFAULT_LIMITS,
    DTYPE_IDS,
    directory_crc32,
    DTYPE_SIZES,
    FLAG_DIRECTORY_CRC32,
    FORMAT_MAJOR,
    FORMAT_MINOR,
    HEADER_CRC_OFFSET,
    HEADER_SIZE,
    HEADER_STRUCT,
    KNOWN_CODECS,
    MAGIC,
    is_valid_tensor_name,
    TENSOR_FIXED_STRUCT,
    TENSOR_TAIL_STRUCT,
    BlockDescriptor,
    ChecksumError,
    CorruptFileError,
    Header,
    InvalidMagicError,
    LimitExceededError,
    Limits,
    TensorDescriptor,
    TruncatedFileError,
    UnsupportedVersionError,
    checked_add,
    shape_logical_bytes,
)

_READ_CHUNK = 1024 * 1024
_ALIGNMENT = 8  # payload alignment; gaps below this are padding


def _check_range(offset: int, length: int, file_length: int, what: str) -> None:
    end = checked_add(offset, length, f"{what} end")
    if offset > file_length or end > file_length:
        raise CorruptFileError(
            f"{what} range [{offset}, {end}) outside file length {file_length}"
        )


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


class HpsiReader:
    def __init__(self, handle: BinaryIO, limits: Limits = DEFAULT_LIMITS):
        # Mirror writer/kernel: a duck-typed limits object bypasses
        # Limits.__post_init__, so inf/bool caps could silently
        # disable the allocation limits (FR-009).
        if type(limits) is not Limits:  # round 34: subclass caps
            raise TypeError("limits must be a Limits instance")
        self._handle = handle
        self._limits = limits
        self._padding_ranges: list[tuple[int, int]] = []
        header, tensors, blocks = self._parse()
        self.header = header
        # Tuples, not lists: verify()/metadata() iterate these, so a
        # mutable public list let caller code (accidental or hostile)
        # clear() the directory and make verify() return 0 -- a false
        # integrity assurance on a corrupt file. Descriptors are
        # already frozen; the directory itself now is too.
        self.tensors = tuple(tensors)
        self.blocks = tuple(blocks)
        self._tensor_by_name = {t.name: t for t in self.tensors}
        self._block_by_id = {b.block_id: b for b in self.blocks}
        # (tensor_id, block_index) -> block, so read_tensor_block() is O(1)
        # instead of a linear scan per block (audit M-06: reading a whole
        # tensor block-by-block was O(blocks^2)). Cross-validation has
        # already proven indices are exactly 0..block_count-1 per tensor,
        # so keys cannot collide.
        self._block_by_position = {
            (b.tensor_id, b.block_index): b for b in self.blocks
        }

    @classmethod
    def open(
        cls,
        path: str | Path,
        limits: Limits = DEFAULT_LIMITS,
        *,
        follow_symlinks: bool = True,
    ) -> "HpsiReader":
        """Open *path*, which must be a regular file.

        Non-regular files (FIFO, device, directory, socket) are rejected
        without blocking: the descriptor is opened ``O_NONBLOCK`` and
        checked with ``fstat`` before any read, so a FIFO path supplied
        by a third party cannot hang the loader (audit B-07). Symlinks
        are followed by default (normal local use); pass
        ``follow_symlinks=False`` when the path itself is untrusted and
        a symlink must be refused atomically (``O_NOFOLLOW``).
        """
        if not isinstance(follow_symlinks, bool):
            raise TypeError("follow_symlinks must be a bool")
        flags = os.O_RDONLY
        flags |= getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_BINARY", 0)
        if not follow_symlinks:
            nofollow = getattr(os, "O_NOFOLLOW", None)
            if nofollow is None:
                raise OSError(
                    "follow_symlinks=False is not supported on this platform"
                )
            flags |= nofollow
        fd = os.open(path, flags)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise CorruptFileError(f"not a regular file: {path}")
            handle = os.fdopen(fd, "rb")  # ownership passes to reader
        except BaseException:
            os.close(fd)
            raise
        try:
            return cls(handle, limits=limits)
        except BaseException:
            handle.close()
            raise

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "HpsiReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- parsing ---------------------------------------------------------

    @staticmethod
    def _checked_chunk(chunk: object, requested: int, what: str) -> bytes:
        # Out-of-contract handle: read(n) returning >n bytes drove the
        # callers' remaining counter negative and looped forever
        # appending (unbounded allocation/hang); non-bytes leaked
        # TypeError. Fail closed deterministically instead.
        if type(chunk) is bytes:
            data = chunk
        elif type(chunk) is bytearray or (
                type(chunk) is memoryview and chunk.itemsize == 1):
            data = bytes(chunk)
        else:
            raise CorruptFileError(
                f"{what}: handle returned {type(chunk).__name__}, not bytes")
        if len(data) > requested:
            raise CorruptFileError(
                f"{what}: handle returned {len(data)} bytes, "
                f"more than the {requested} requested")
        return data

    # Out-of-contract seek/tell: a non-int tell() leaked TypeError
    # (str/None) or was silently accepted (float length); a seek
    # landing elsewhere read the wrong region and relied on CRC
    # luck; a lying tell() hid trailing bytes past the reported
    # EOF; seek/tell/read raising leaked ValueError/OSError
    # (use-after-close keeps its pinned ValueError). Validate
    # position via tell() -- seek()'s return value is ignored, so
    # handles returning None stay
    # accepted -- and fail closed deterministically.
    def _handle_error(self, what: str, op: str, exc: Exception):
        # Pinned contract: use-after-close surfaces the handle's
        # ValueError; every other seek/tell/read failure is a
        # deterministic CorruptFileError.
        if isinstance(exc, ValueError) and \
                getattr(self._handle, "closed", False) is True:
            raise exc
        raise CorruptFileError(
            f"{what}: handle {op} failed: {exc}") from exc

    def _tell(self, what: str) -> int:
        try:
            pos = self._handle.tell()
        except (OSError, ValueError, TypeError) as exc:
            self._handle_error(what, "tell", exc)
        if type(pos) is not int or pos < 0:
            raise CorruptFileError(
                f"{what}: handle tell returned {pos!r}, not a "
                f"non-negative int")
        return pos

    def _seek_to(self, offset: int, what: str) -> None:
        try:
            self._handle.seek(offset)
        except (OSError, ValueError, TypeError) as exc:
            self._handle_error(what, "seek", exc)
        pos = self._tell(what)
        if pos != offset:
            raise CorruptFileError(
                f"{what}: handle seek landed at {pos}, expected {offset}")

    def _read_raw(self, requested: int, what: str) -> bytes:
        try:
            chunk = self._handle.read(requested)
        except (OSError, ValueError, TypeError) as exc:
            self._handle_error(what, "read", exc)
        return self._checked_chunk(chunk, requested, what)

    def _check_unchanged(self, what: str, directories: bool = False,
                         file_length: int | None = None,
                         check_padding: bool = True) -> None:
        if file_length is None:
            file_length = self.header.file_length
        # The file may change after open (append/truncate/swap by
        # another writer): payload CRCs catch payload swaps, but an
        # appended tail or swapped header/directory left verify()
        # reporting success on a file that is no longer the one that
        # was parsed. Re-pin length (and, for verify, the directory
        # digest) against the values proven at open.
        try:
            self._handle.seek(0, 2)
        except (OSError, ValueError, TypeError) as exc:
            self._handle_error(what, "seek", exc)
        length = self._tell(what)
        if length != file_length:
            raise CorruptFileError(
                f"{what}: file length changed after open: "
                f"{file_length} -> {length}")
        # A tell() capping at the opened length hid a post-open
        # append from the length re-pin above (the open-time probe
        # in _parse had no counterpart here); probe one byte past
        # the pinned EOF like _parse does.
        self._seek_to(file_length, what)
        if self._read_raw(1, what):
            raise CorruptFileError(
                f"{what}: bytes beyond file length "
                f"{file_length} after open")
        if directories:
            # Non-zero alignment padding is hidden data verify()
            # rejects; read_block() must not return payload from a
            # file whose padding was flipped after open either.
            for start, stop in (self._padding_ranges
                                if check_padding else ()):
                if any(self._read_exact_at(start, stop - start, what)):
                    raise CorruptFileError(
                        f"{what}: non-zero alignment padding at "
                        f"offset {start} after open")
            digest = 0
            for offset, size in self._directory_regions:
                digest = zlib.crc32(
                    self._read_exact_at(offset, size, what), digest)
            if digest & 0xFFFFFFFF != self._directory_digest:
                raise CorruptFileError(
                    f"{what}: header/directory changed after open")

    def _read_exact_at(self, offset: int, length: int, what: str) -> bytes:
        # BinaryIO.read(n) may return fewer than n bytes (raw/unbuffered
        # handles); loop like verify() instead of misreporting a short
        # read as truncation. Only a genuine EOF (empty read) truncates.
        self._seek_to(offset, what)
        chunks = []
        remaining = length
        while remaining:
            chunk = self._read_raw(remaining, what)
            if not chunk:
                raise TruncatedFileError(
                    f"{what}: expected {length} bytes at {offset}, "
                    f"got {length - remaining}"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _parse(self) -> tuple[Header, list[TensorDescriptor], list[BlockDescriptor]]:
        limits = self._limits
        try:
            self._handle.seek(0, 2)
        except (OSError, ValueError, TypeError) as exc:
            self._handle_error("file length", "seek", exc)
        file_length = self._tell("file length")
        if file_length > limits.max_file_bytes:
            raise LimitExceededError(
                f"file length {file_length} exceeds limit {limits.max_file_bytes}"
            )
        if file_length < HEADER_SIZE:
            raise TruncatedFileError(
                f"file length {file_length} smaller than header {HEADER_SIZE}"
            )
        # A tell() understating the real length would hide trailing
        # bytes past the reported EOF; seek to the reported EOF
        # (seek(0, 2) landed at the real one) and probe one byte.
        self._seek_to(file_length, "trailing bytes")
        if self._read_raw(1, "trailing bytes"):
            raise CorruptFileError(
                f"bytes beyond reported file length {file_length}")
        raw_header = self._read_exact_at(0, HEADER_SIZE, "header")
        (magic, major, minor, flags, header_size, t_off, t_len,
         b_off, b_len, declared_length, header_crc, reserved) = (
            HEADER_STRUCT.unpack(raw_header)
        )
        if magic != MAGIC:
            raise InvalidMagicError(f"bad magic {magic!r}, expected {MAGIC!r}")
        if major != FORMAT_MAJOR:
            raise UnsupportedVersionError(
                f"unsupported major version {major} (reader supports {FORMAT_MAJOR}.x)"
            )
        if flags & ~FLAG_DIRECTORY_CRC32:
            raise UnsupportedVersionError(f"unknown mandatory header flags {flags:#x}")
        if header_size != HEADER_SIZE:
            raise CorruptFileError(f"header size {header_size} != {HEADER_SIZE}")
        # Directory CRC-32 (format 0.2, flag bit 0; reserved field):
        # legacy minor <= 1 must carry neither flag nor CRC; minor 2
        # must carry both (a flag-less 0.2 header is a downgrade);
        # a newer minor may carry the flag, verified identically.
        if minor <= 1 and flags:
            raise UnsupportedVersionError(
                f"directory-CRC flag in legacy format {major}.{minor}")
        if minor == 2 and not flags & FLAG_DIRECTORY_CRC32:
            raise CorruptFileError(
                "format 0.2 header missing directory-CRC flag")
        if not flags & FLAG_DIRECTORY_CRC32 and reserved != 0:
            raise CorruptFileError(
                "reserved header field must be zero without directory CRC")
        crc_input = bytearray(raw_header)
        struct.pack_into("<I", crc_input, HEADER_CRC_OFFSET, 0)
        if zlib.crc32(bytes(crc_input)) & 0xFFFFFFFF != header_crc:
            raise ChecksumError("header CRC-32 mismatch")
        if declared_length != file_length:
            raise CorruptFileError(
                f"declared file length {declared_length} != actual {file_length}"
            )
        for what, off, length in (
            ("tensor directory", t_off, t_len),
            ("block directory", b_off, b_len),
        ):
            if length > limits.max_directory_bytes:
                raise LimitExceededError(f"{what} length {length} exceeds limit")
            if length < 4:
                raise CorruptFileError(f"{what} too small: {length}")
            _check_range(off, length, file_length, what)
            if _overlaps(off, off + length, 0, HEADER_SIZE):
                raise CorruptFileError(f"{what} overlaps header")
        if _overlaps(t_off, t_off + t_len, b_off, b_off + b_len):
            raise CorruptFileError("tensor and block directories overlap")

        header = Header(major, minor, flags, t_off, t_len, b_off, b_len, file_length)
        tensor_dir = self._read_exact_at(t_off, t_len, "tensor directory")
        block_dir = self._read_exact_at(b_off, b_len, "block directory")
        if flags & FLAG_DIRECTORY_CRC32 and \
                directory_crc32(tensor_dir, block_dir) != reserved:
            raise ChecksumError("directory CRC-32 mismatch")
        # Post-open mutation pin: verify() re-reads header+directories
        # and compares this digest, so a same-size swap after open
        # cannot keep a stale directory's integrity assurance.
        self._directory_regions = (
            (0, HEADER_SIZE), (t_off, t_len), (b_off, b_len))
        self._directory_digest = zlib.crc32(
            raw_header + tensor_dir + block_dir) & 0xFFFFFFFF
        tensors = self._parse_tensors(tensor_dir)
        blocks = self._parse_blocks(block_dir)
        self._cross_validate(header, tensors, blocks)
        # Torn parse: a mutation landing during open (append/
        # truncate after the length probe, header/directory flip
        # after those bytes were read) opened successfully on a
        # file that was no longer the one parsed; only a later
        # verify() caught it. Re-pin length+digest at end of
        # parse like verify()/read_block(). Padding stays
        # verify-only (pinned contract: open reads header+
        # directories only), so check_padding=False here.
        self._check_unchanged("open", directories=True,
                              file_length=file_length,
                              check_padding=False)
        return header, tensors, blocks

    def _parse_tensors(self, data: bytes) -> list[TensorDescriptor]:
        limits = self._limits
        (count,) = struct.unpack_from("<I", data, 0)
        if count > limits.max_tensors:
            raise LimitExceededError(f"tensor count {count} exceeds limit")
        pos = 4
        tensors: list[TensorDescriptor] = []
        seen_ids: set[int] = set()
        seen_names: set[str] = set()
        for _ in range(count):
            if pos + TENSOR_FIXED_STRUCT.size > len(data):
                raise TruncatedFileError("tensor directory truncated in fixed record")
            tensor_id, name_len, rank, dtype_code, codec = (
                TENSOR_FIXED_STRUCT.unpack_from(data, pos)
            )
            pos += TENSOR_FIXED_STRUCT.size
            if name_len > limits.max_name_bytes:
                raise LimitExceededError(f"tensor name length {name_len} exceeds limit")
            if rank > limits.max_rank:
                raise LimitExceededError(f"tensor rank {rank} exceeds limit")
            needed = name_len + rank * 8 + TENSOR_TAIL_STRUCT.size
            if pos + needed > len(data):
                raise TruncatedFileError("tensor directory truncated in variable record")
            name_bytes = data[pos : pos + name_len]
            pos += name_len
            try:
                name = name_bytes.decode("ascii")
            except UnicodeDecodeError as exc:
                raise CorruptFileError("tensor name is not ASCII") from exc
            if not is_valid_tensor_name(name):
                raise CorruptFileError(f"invalid tensor name {name!r}")
            shape = struct.unpack_from(f"<{rank}Q", data, pos) if rank else ()
            pos += rank * 8
            logical_bytes, first_block, block_count = (
                TENSOR_TAIL_STRUCT.unpack_from(data, pos)
            )
            pos += TENSOR_TAIL_STRUCT.size
            if dtype_code not in DTYPE_SIZES:
                raise CorruptFileError(f"unknown dtype code {dtype_code}")
            dtype = DTYPE_SIZES[dtype_code][0]
            if codec not in KNOWN_CODECS:
                raise UnsupportedVersionError(f"unknown codec {codec}")
            expected = shape_logical_bytes(tuple(shape), dtype, limits)
            if logical_bytes != expected:
                raise CorruptFileError(
                    f"tensor {name!r}: logical bytes {logical_bytes} != {expected}"
                )
            if tensor_id in seen_ids:
                raise CorruptFileError(f"duplicate tensor id {tensor_id}")
            if name in seen_names:
                raise CorruptFileError(identity.duplicate_name_message(name))
            seen_ids.add(tensor_id)
            seen_names.add(name)
            tensors.append(TensorDescriptor(
                tensor_id, name, tuple(shape), dtype, codec,
                logical_bytes, first_block, block_count,
            ))
        if pos != len(data):
            raise CorruptFileError(
                f"tensor directory has {len(data) - pos} trailing bytes"
            )
        return tensors

    def _parse_blocks(self, data: bytes) -> list[BlockDescriptor]:
        limits = self._limits
        (count,) = struct.unpack_from("<I", data, 0)
        if count > limits.max_blocks:
            raise LimitExceededError(f"block count {count} exceeds limit")
        expected_length = 4 + count * BLOCK_STRUCT.size
        if len(data) != expected_length:
            raise CorruptFileError(
                f"block directory length {len(data)} != {expected_length} "
                f"for {count} blocks"
            )
        blocks: list[BlockDescriptor] = []
        seen_ids: set[int] = set()
        pos = 4
        for _ in range(count):
            (block_id, tensor_id, block_index, reserved, logical_offset,
             payload_offset, stored_length, logical_length, crc, codec,
             block_flags) = BLOCK_STRUCT.unpack_from(data, pos)
            pos += BLOCK_STRUCT.size
            if reserved != 0 or block_flags != 0:
                raise CorruptFileError("block reserved/flags must be zero in v0")
            if codec not in KNOWN_CODECS:
                raise UnsupportedVersionError(f"unknown codec {codec}")
            if stored_length > limits.max_block_bytes:
                raise LimitExceededError(
                    f"block {block_id} stored length {stored_length} exceeds limit"
                )
            if block_id in seen_ids:
                raise CorruptFileError(f"duplicate block id {block_id}")
            seen_ids.add(block_id)
            blocks.append(BlockDescriptor(
                block_id, tensor_id, block_index, logical_offset,
                payload_offset, stored_length, logical_length, crc, codec,
            ))
        return blocks

    def _cross_validate(
        self,
        header: Header,
        tensors: list[TensorDescriptor],
        blocks: list[BlockDescriptor],
    ) -> None:
        by_id = {t.tensor_id: t for t in tensors}
        protected = [
            (0, HEADER_SIZE, "header"),
            (header.tensor_dir_offset,
             header.tensor_dir_offset + header.tensor_dir_length, "tensor directory"),
            (header.block_dir_offset,
             header.block_dir_offset + header.block_dir_length, "block directory"),
        ]
        payload_ranges: list[tuple[int, int, int]] = []
        for block in blocks:
            tensor = by_id.get(block.tensor_id)
            if tensor is None:
                raise CorruptFileError(
                    f"block {block.block_id} references unknown tensor {block.tensor_id}"
                )
            if block.codec != tensor.codec:
                raise CorruptFileError(f"block {block.block_id} codec != tensor codec")
            if block.codec == CODEC_RAW and block.stored_length != block.logical_length:
                raise CorruptFileError(
                    f"raw block {block.block_id}: stored != logical length"
                )
            if block.logical_length == 0:
                raise CorruptFileError(f"block {block.block_id} has zero logical length")
            _check_range(
                block.payload_offset, block.stored_length,
                header.file_length, f"block {block.block_id} payload",
            )
            end = block.payload_offset + block.stored_length
            for start, stop, what in protected:
                if _overlaps(block.payload_offset, end, start, stop):
                    raise CorruptFileError(
                        f"block {block.block_id} payload overlaps {what}"
                    )
            payload_ranges.append((block.payload_offset, end, block.block_id))
        payload_ranges.sort()
        for (a_start, a_end, a_id), (b_start, _b_end, b_id) in zip(
            payload_ranges, payload_ranges[1:]
        ):
            if b_start < a_end:
                raise CorruptFileError(f"blocks {a_id} and {b_id} payloads overlap")

        # Unreferenced bytes (audit B-01): in a format minor this reader
        # fully knows (<= FORMAT_MINOR) every byte must belong to the
        # header, a directory or a payload, apart from <8-byte alignment
        # padding. A larger gap is hidden/unaccounted data. For a newer
        # minor, unreferenced regions may be optional additions an old
        # reader skips (constitution principle 7; unknown *mandatory*
        # features are already rejected via flags/codecs), so gaps are
        # tolerated there -- rejecting unknown minors outright would
        # break the documented minor-compatibility rule (audit B-02).
        if header.minor <= FORMAT_MINOR:
            referenced = sorted(
                [(start, stop) for start, stop, _ in protected]
                + [(start, stop) for start, stop, _ in payload_ranges]
            )
            cursor = 0
            for start, stop in referenced:
                if start - cursor >= _ALIGNMENT:
                    raise CorruptFileError(
                        f"{start - cursor} unreferenced bytes at offset {cursor} "
                        f"in format {header.major}.{header.minor}"
                    )
                if start > cursor:
                    self._padding_ranges.append((cursor, start))
                cursor = max(cursor, stop)
            if header.file_length - cursor >= _ALIGNMENT:
                raise CorruptFileError(
                    f"{header.file_length - cursor} unreferenced trailing "
                    f"bytes at offset {cursor} in format "
                    f"{header.major}.{header.minor}"
                )
            if header.file_length > cursor:
                self._padding_ranges.append((cursor, header.file_length))

        blocks_by_tensor: dict[int, list[BlockDescriptor]] = {}
        for block in blocks:
            blocks_by_tensor.setdefault(block.tensor_id, []).append(block)
        for tensor in tensors:
            owned = sorted(
                blocks_by_tensor.get(tensor.tensor_id, []),
                key=lambda b: b.block_index,
            )
            if len(owned) != tensor.block_count:
                raise CorruptFileError(
                    f"tensor {tensor.name!r}: block_count {tensor.block_count} "
                    f"!= actual {len(owned)}"
                )
            if owned and min(b.block_id for b in owned) != tensor.first_block:
                raise CorruptFileError(
                    f"tensor {tensor.name!r}: first_block mismatch"
                )
            cursor = 0
            for expected_index, block in enumerate(owned):
                if block.block_index != expected_index:
                    raise CorruptFileError(
                        f"tensor {tensor.name!r}: block index gap at {expected_index}"
                    )
                if block.logical_offset != cursor:
                    raise CorruptFileError(
                        f"tensor {tensor.name!r}: logical coverage gap/overlap "
                        f"at block {block.block_index}"
                    )
                cursor = checked_add(cursor, block.logical_length, "logical cursor")
            if cursor != tensor.logical_bytes:
                raise CorruptFileError(
                    f"tensor {tensor.name!r}: blocks cover {cursor} "
                    f"of {tensor.logical_bytes} logical bytes"
                )

    # -- access ----------------------------------------------------------

    def tensor(self, name: str) -> TensorDescriptor:
        # Non-str/unhashable names fail closed as unknown, like every
        # other entry point, instead of leaking TypeError.
        # Exact type (round 39): a str subclass with forged
        # __hash__/__eq__ resolved a name never in the container
        # ("zzz") to tensor "a".
        if type(name) is not str:
            raise KeyError(f"unknown tensor {name!r}")
        try:
            return self._tensor_by_name[name]
        except KeyError:
            raise KeyError(f"unknown tensor {name!r}") from None

    def read_block(self, block_id: int) -> bytes:
        """Read one block by id, verifying CRC-32 before returning."""
        # bool/float alias int keys (True == 1 == 1.0): reject like
        # read_tensor_block/locate_flat instead of silently reading
        # block 1 for a non-int id.
        # Exact type (round 39): an int subclass with forged
        # __hash__/__eq__ read block 0 for id 999.
        if type(block_id) is not int:
            raise KeyError(f"unknown block id {block_id!r}")
        try:
            block = self._block_by_id[block_id]
        except KeyError:
            raise KeyError(f"unknown block id {block_id}") from None
        data = self._read_exact_at(
            block.payload_offset, block.stored_length, f"block {block_id} payload"
        )
        # One end re-pin, not start+end: it runs before any byte is
        # returned, so it catches a length/directory/padding
        # mutation landing before or during the payload read (a
        # pre-read truncation surfaces as TruncatedFileError from
        # the payload read itself). The start re-pin only doubled
        # the header+directory bytes read per block (FR-008 cost)
        # without changing what can be returned.
        self._check_unchanged(f"block {block_id} payload", directories=True)
        if zlib.crc32(data) & 0xFFFFFFFF != block.crc32:
            raise ChecksumError(f"block {block_id} CRC-32 mismatch")
        return data

    def read_tensor_block(self, tensor_name: str, block_index: int) -> bytes:
        tensor = self.tensor(tensor_name)
        if type(block_index) is not int:  # round 39: forged identity
            raise KeyError(f"tensor {tensor_name!r} has no block {block_index!r}")
        block = self._block_by_position.get((tensor.tensor_id, block_index))
        if block is None:
            raise KeyError(f"tensor {tensor_name!r} has no block {block_index}")
        return self.read_block(block.block_id)

    def iter_tensor_blocks(self, tensor_name: str):
        """Yield a tensor's blocks in logical order, CRC-verified.

        Streaming counterpart of :meth:`read_tensor`: one block in
        memory at a time, each seeked to directly (FR-008). Unknown
        names raise ``KeyError`` before any payload read.
        """
        tensor = self.tensor(tensor_name)
        if tensor.block_count == 0:
            # Empty tensor: no read_block() would re-pin, so a
            # post-open mutation/close passed silently as b"".
            self._check_unchanged(
                f"tensor {tensor_name!r} blocks", directories=True)
        for index in range(tensor.block_count):
            yield self.read_tensor_block(tensor_name, index)

    def read_tensor(self, tensor_name: str) -> bytes:
        """Return a tensor's full logical bytes, CRC-verified per block.

        Materialises the whole tensor (bounded by the reader limits'
        ``max_tensor_bytes``); prefer :meth:`iter_tensor_blocks` for
        large tensors. This is the join every consumer otherwise
        hand-rolls over :meth:`read_tensor_block`.
        """
        return b"".join(self.iter_tensor_blocks(tensor_name))

    def verify(self) -> int:
        """Stream-verify every block checksum; return number of blocks."""
        # No start re-pin: each pass ends with one before success
        # can be reported, catching pre-pass mutation too.
        # Two CRC passes: a payload flipped after its block was
        # checked in the first pass (concurrent writer) escaped
        # the end re-pin, which only re-pins length/directory/
        # padding, so verify() reported success on a now-corrupt
        # file. The second pass catches flips landing during the
        # first; a flip during the second pass itself remains an
        # inherent TOCTOU window (no snapshot/locking in format).
        for _pass in range(2):
            self._verify_blocks_once()
            self._check_unchanged("verify", directories=True)
        return len(self.blocks)

    def _verify_blocks_once(self) -> None:
        for block in self.blocks:
            crc = 0
            remaining = block.stored_length
            self._seek_to(block.payload_offset,
                          f"block {block.block_id} payload")
            while remaining:
                want = min(_READ_CHUNK, remaining)
                chunk = self._read_raw(
                    want, f"block {block.block_id} payload")
                if not chunk:
                    raise TruncatedFileError(
                        f"block {block.block_id} payload truncated during verify"
                    )
                crc = zlib.crc32(chunk, crc)
                remaining -= len(chunk)
            if crc & 0xFFFFFFFF != block.crc32:
                raise ChecksumError(f"block {block.block_id} CRC-32 mismatch")
        # Alignment padding must be zero (writer determinism contract);
        # non-zero padding is hidden data in a known-minor file. Checked
        # here, not at open, so opening still reads header+directories
        # only (FR-007).
        for start, stop in self._padding_ranges:
            if any(self._read_exact_at(start, stop - start, "padding")):
                raise CorruptFileError(
                    f"non-zero alignment padding at offset {start}"
                )

    # -- mathematical location / exact-item access -----------------------
    # Location is pure arithmetic on shape, dtype and the block
    # directory: no payload byte is read to find where an item lives,
    # and item/range reads touch only the overlapping block payloads.

    def _tensor_blocks(self, tensor: TensorDescriptor) -> list[BlockDescriptor]:
        return [self._block_by_position[(tensor.tensor_id, i)]
                for i in range(tensor.block_count)]

    def locate_flat(self, tensor_name: str, flat_index: int) -> dict:
        """Locate one element by flat (row-major) index, metadata only."""
        tensor = self.tensor(tensor_name)
        # Exact type (round 39): a lying-comparison int subclass
        # passed 0 <= 999 < 4 and locate_flat returned a payload
        # offset outside the tensor/file.
        if type(flat_index) is not int:
            raise KeyError(f"flat index {flat_index!r} is not an int")
        count = tensor.logical_bytes // DTYPE_SIZES[DTYPE_IDS[tensor.dtype]][1]
        if not 0 <= flat_index < count:
            raise KeyError(
                f"flat index {flat_index} outside 0..{count - 1} "
                f"for tensor {tensor_name!r}")
        byte_offset = flat_index * DTYPE_SIZES[DTYPE_IDS[tensor.dtype]][1]
        blocks = self._tensor_blocks(tensor)
        # Binary search over logical offsets (directory arithmetic).
        lo, hi = 0, len(blocks) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if blocks[mid].logical_offset <= byte_offset:
                lo = mid
            else:
                hi = mid - 1
        block = blocks[lo]
        within = byte_offset - block.logical_offset
        return {
            "tensor": tensor.name, "flat_index": flat_index,
            "byte_offset": byte_offset, "block_id": block.block_id,
            "block_index": block.block_index, "offset_in_block": within,
            "payload_offset": block.payload_offset + within,
            "element_bytes": DTYPE_SIZES[DTYPE_IDS[tensor.dtype]][1],
        }

    def locate(self, tensor_name: str, coords: tuple[int, ...]) -> dict:
        """Locate one element by coordinates (row-major strides)."""
        tensor = self.tensor(tensor_name)
        # Exact container (round 39): a shifting-__iter__ list
        # located coord 0 but reported coords [3].
        if type(coords) not in (tuple, list):
            raise KeyError(
                f"coords {coords!r} rank != shape {tensor.shape!r}")
        if len(coords) != len(tensor.shape):
            raise KeyError(
                f"coords {coords!r} rank != shape {tensor.shape!r}")
        flat = 0
        for coord, dim in zip(coords, tensor.shape):
            if type(coord) is not int or not 0 <= coord < dim:
                raise KeyError(
                    f"coord {coord!r} outside 0..{dim - 1} "
                    f"for tensor {tensor_name!r}")
            flat = flat * dim + coord
        result = self.locate_flat(tensor_name, flat)
        result["coords"] = list(coords)
        return result

    def read_range(self, tensor_name: str, start: int, length: int) -> bytes:
        """Exact logical byte range; reads only overlapping blocks."""
        tensor = self.tensor(tensor_name)
        for value, what in ((start, "start"), (length, "length")):
            if type(value) is not int or value < 0:
                raise KeyError(f"{what} {value!r} is not a non-negative int")
        if start + length > tensor.logical_bytes:
            raise KeyError(
                f"range {start}+{length} exceeds {tensor.logical_bytes} "
                f"logical bytes of {tensor_name!r}")
        if length == 0:
            # Zero-length read touches no block, so no read_block()
            # re-pin ran: append/swap/close after open returned b""
            # as if from the parsed file. Fail closed like any read.
            self._check_unchanged(
                f"tensor {tensor_name!r} range", directories=True)
            return b""
        out = bytearray()
        for block in self._tensor_blocks(tensor):
            b_start = block.logical_offset
            b_end = b_start + block.logical_length
            if b_end <= start or b_start >= start + length:
                continue
            data = self.read_block(block.block_id)  # CRC-verified
            out += data[max(start, b_start) - b_start:
                        min(start + length, b_end) - b_start]
        return bytes(out)

    def read_item(self, tensor_name: str, coords: tuple[int, ...]) -> bytes:
        """Exact bytes of one element, from its block(s) only."""
        loc = self.locate(tensor_name, coords)
        return self.read_range(tensor_name, loc["byte_offset"],
                               loc["element_bytes"])

    def block_summary(self, tensor_name: str, block_index: int) -> dict:
        """Per-block summary from the directory alone; no payload read."""
        tensor = self.tensor(tensor_name)
        if type(block_index) is not int:  # round 39: forged identity
            raise KeyError(
                f"tensor {tensor_name!r} has no block {block_index!r}")
        block = self._block_by_position.get((tensor.tensor_id, block_index))
        if block is None:
            raise KeyError(f"tensor {tensor_name!r} has no block {block_index}")
        return {
            "tensor": tensor.name, "block_id": block.block_id,
            "block_index": block.block_index,
            "logical_offset": block.logical_offset,
            "logical_length": block.logical_length,
            "payload_offset": block.payload_offset,
            "stored_length": block.stored_length,
            "stored_over_logical": (
                block.stored_length / block.logical_length
                if block.logical_length else None),
            "crc32": f"{block.crc32:08x}", "codec": block.codec,
        }

    def metadata(self) -> dict:
        """Metadata only; never touches payload bytes."""
        return {
            "format": f"{self.header.major}.{self.header.minor}",
            "file_length": self.header.file_length,
            "tensors": [
                {
                    "id": t.tensor_id,
                    "name": t.name,
                    "shape": list(t.shape),
                    "dtype": t.dtype,
                    "codec": t.codec,
                    "logical_bytes": t.logical_bytes,
                    "block_count": t.block_count,
                }
                for t in self.tensors
            ],
            "blocks": [
                {
                    "id": b.block_id,
                    "tensor_id": b.tensor_id,
                    "index": b.block_index,
                    "logical_offset": b.logical_offset,
                    "payload_offset": b.payload_offset,
                    "stored_length": b.stored_length,
                    "logical_length": b.logical_length,
                    "crc32": f"{b.crc32:08x}",
                }
                for b in self.blocks
            ],
        }
