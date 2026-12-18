"""Adaptive exact sparse-tile encoding (opt-in, fail-closed, stdlib only).

Gap this fills: the queued pruning/sparsity slices (Wanda N:M, SpQR
outliers, sparse down-proj, neuron predictor) decide *which* weights
survive, but none defines how the surviving tile is *stored*.  Storing
a pruned tile densely wastes bytes on zeros; storing it as naive
(value, uint16 index) pairs wastes bytes on indices -- at 10% density
the index stream is twice the value stream.  Which representation is
smallest depends on density *and* on how the nonzeros are arranged
(scattered vs clustered), so this module picks, per tile, the smallest
of four exact encodings and can consume the encoded form directly
(iterate nonzeros / sparse dot) without materializing the dense tile.

Tile model: a flat sequence of int8 codes in [-128, 127]; code 0 means
pruned/absent.  (Codes are whatever an upstream quantizer produced;
this layer is lossless with respect to the codes, it does not quantize
and makes no quality claim.)

Wire format: header = 1 format byte + unsigned LEB128 ``n`` + unsigned
LEB128 ``nnz``, then the payload:

- ``dense``  (0): ``n`` raw signed bytes.
- ``bitmap`` (1): ``ceil(n/8)`` bitmap bytes (bit i = LSB-first within
  byte i//8; padding bits past ``n`` must be zero) followed by ``nnz``
  value bytes in index order.
- ``delta``  (2): interleaved (gap, value) pairs.  First gap = first
  index; later gaps = index - prev_index - 1 (zeros skipped).  Gaps are
  unsigned LEB128; values are single signed bytes, never zero.
- ``rle``    (3): runs of consecutive nonzeros.  Each run is
  (gap, run_length, values...): gap = zeros before the run (for later
  runs >= 1, otherwise the runs would merge), run_length >= 1, values
  are ``run_length`` signed bytes, never zero.

Decoding is canonical and fail-closed: non-minimal varints, truncated
or trailing bytes, nnz mismatches, zero values in sparse payloads,
out-of-range or non-increasing indices, nonzero bitmap padding and
unknown format bytes all raise :class:`SparseTileEncodingError` with
no partial result.  ``encode_tile`` chooses the smallest total size
(header included); ties break toward the lower format id, so encoding
is deterministic.  Nothing imports this module by default; every entry
point requires ``enabled=True`` exactly (``1`` does not count).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

__all__ = [
    "SparseTileEncodingError",
    "FORMAT_DENSE",
    "FORMAT_BITMAP",
    "FORMAT_DELTA",
    "FORMAT_RLE",
    "FORMAT_NAMES",
    "MAX_TILE_CODES",
    "encode_tile",
    "encode_tile_as",
    "candidate_sizes",
    "decode_tile",
    "iter_nonzeros",
    "sparse_dot",
    "bits_per_weight",
]

FORMAT_DENSE = 0
FORMAT_BITMAP = 1
FORMAT_DELTA = 2
FORMAT_RLE = 3
FORMAT_NAMES = {
    FORMAT_DENSE: "dense",
    FORMAT_BITMAP: "bitmap",
    FORMAT_DELTA: "delta",
    FORMAT_RLE: "rle",
}

MAX_TILE_CODES = 1 << 24
_MAX_VARINT_BYTES = 5  # enough for values < 2**35; we cap far below


class SparseTileEncodingError(ValueError):
    """Raised for any invalid input or corrupt encoded tile."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise SparseTileEncodingError(
            "sparse tile encoding is opt-in: pass enabled=True exactly"
        )


def _validate_codes(codes: object) -> List[int]:
    if isinstance(codes, (str, bytes, bytearray)) or not isinstance(
        codes, Sequence
    ):
        raise SparseTileEncodingError("codes must be a sequence of int8 ints")
    n = len(codes)
    if n == 0 or n > MAX_TILE_CODES:
        raise SparseTileEncodingError(
            f"tile length must be in [1, {MAX_TILE_CODES}], got {n}"
        )
    out: List[int] = []
    for c in codes:
        if isinstance(c, bool) or not isinstance(c, int):
            raise SparseTileEncodingError(f"code is not an int: {c!r}")
        if c < -128 or c > 127:
            raise SparseTileEncodingError(f"code out of int8 range: {c}")
        out.append(c)
    return out


def _encode_varint(value: int) -> bytes:
    if value < 0:
        raise SparseTileEncodingError("varint cannot encode negatives")
    buf = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            buf.append(byte | 0x80)
        else:
            buf.append(byte)
            return bytes(buf)


def _decode_varint(data: bytes, pos: int) -> Tuple[int, int]:
    """Decode a canonical (minimal) unsigned LEB128 at ``pos``."""
    result = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(data):
            raise SparseTileEncodingError("truncated varint")
        if pos - start >= _MAX_VARINT_BYTES:
            raise SparseTileEncodingError("varint too long")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not (byte & 0x80):
            break
    if _encode_varint(result) != data[start:pos]:
        raise SparseTileEncodingError("non-canonical (non-minimal) varint")
    return result, pos


def _header(fmt: int, n: int, nnz: int) -> bytes:
    return bytes([fmt]) + _encode_varint(n) + _encode_varint(nnz)


def _nonzeros(codes: List[int]) -> List[Tuple[int, int]]:
    return [(i, c) for i, c in enumerate(codes) if c != 0]


def _payload_dense(codes: List[int]) -> bytes:
    return bytes(c & 0xFF for c in codes)


def _payload_bitmap(codes: List[int], nz: List[Tuple[int, int]]) -> bytes:
    bitmap = bytearray((len(codes) + 7) // 8)
    for i, _ in nz:
        bitmap[i // 8] |= 1 << (i % 8)
    return bytes(bitmap) + bytes(c & 0xFF for _, c in nz)


def _payload_delta(nz: List[Tuple[int, int]]) -> bytes:
    buf = bytearray()
    prev = -1
    for i, c in nz:
        buf += _encode_varint(i - prev - 1)
        buf.append(c & 0xFF)
        prev = i
    return bytes(buf)


def _runs(nz: List[Tuple[int, int]]) -> List[Tuple[int, List[int]]]:
    """Group nonzeros into (start_index, values) maximal runs."""
    runs: List[Tuple[int, List[int]]] = []
    for i, c in nz:
        if runs and runs[-1][0] + len(runs[-1][1]) == i:
            runs[-1][1].append(c)
        else:
            runs.append((i, [c]))
    return runs


def _payload_rle(nz: List[Tuple[int, int]]) -> bytes:
    buf = bytearray()
    prev_end = 0  # index just past the previous run
    for start, values in _runs(nz):
        buf += _encode_varint(start - prev_end)
        buf += _encode_varint(len(values))
        buf += bytes(c & 0xFF for c in values)
        prev_end = start + len(values)
    return bytes(buf)


_PAYLOAD_BUILDERS = {
    FORMAT_DENSE: lambda codes, nz: _payload_dense(codes),
    FORMAT_BITMAP: _payload_bitmap,
    FORMAT_DELTA: lambda codes, nz: _payload_delta(nz),
    FORMAT_RLE: lambda codes, nz: _payload_rle(nz),
}


def candidate_sizes(codes: Sequence[int], *, enabled: bool = False) -> Dict[str, int]:
    """Total encoded size (header included) of every candidate format."""
    _require_enabled(enabled)
    validated = _validate_codes(codes)
    nz = _nonzeros(validated)
    sizes: Dict[str, int] = {}
    for fmt in sorted(FORMAT_NAMES):
        payload = _PAYLOAD_BUILDERS[fmt](validated, nz)
        sizes[FORMAT_NAMES[fmt]] = len(_header(fmt, len(validated), len(nz))) + len(
            payload
        )
    return sizes


def encode_tile_as(
    codes: Sequence[int], fmt: int, *, enabled: bool = False
) -> bytes:
    """Encode with a forced format (benchmarks/tests); still exact."""
    _require_enabled(enabled)
    if isinstance(fmt, bool) or fmt not in FORMAT_NAMES:
        raise SparseTileEncodingError(f"unknown format: {fmt!r}")
    validated = _validate_codes(codes)
    nz = _nonzeros(validated)
    return _header(fmt, len(validated), len(nz)) + _PAYLOAD_BUILDERS[fmt](
        validated, nz
    )


def encode_tile(codes: Sequence[int], *, enabled: bool = False) -> bytes:
    """Encode choosing the smallest exact representation for this tile."""
    _require_enabled(enabled)
    validated = _validate_codes(codes)
    nz = _nonzeros(validated)
    best: bytes | None = None
    for fmt in sorted(FORMAT_NAMES):  # tie -> lower format id wins
        blob = _header(fmt, len(validated), len(nz)) + _PAYLOAD_BUILDERS[fmt](
            validated, nz
        )
        if best is None or len(blob) < len(best):
            best = blob
    assert best is not None
    return best


def _parse_header(data: object) -> Tuple[int, int, int, int]:
    if not isinstance(data, (bytes, bytearray)):
        raise SparseTileEncodingError("encoded tile must be bytes")
    data = bytes(data)
    if len(data) < 3:
        raise SparseTileEncodingError("encoded tile too short for header")
    fmt = data[0]
    if fmt not in FORMAT_NAMES:
        raise SparseTileEncodingError(f"unknown format byte: {fmt}")
    n, pos = _decode_varint(data, 1)
    nnz, pos = _decode_varint(data, pos)
    if n == 0 or n > MAX_TILE_CODES:
        raise SparseTileEncodingError(f"tile length out of range: {n}")
    if nnz > n:
        raise SparseTileEncodingError(f"nnz {nnz} exceeds tile length {n}")
    return fmt, n, nnz, pos


def _signed(byte: int) -> int:
    return byte - 256 if byte >= 128 else byte


def _iter_nonzeros_parsed(
    data: bytes, fmt: int, n: int, nnz: int, pos: int
) -> Iterator[Tuple[int, int]]:
    count = 0
    if fmt == FORMAT_DENSE:
        if len(data) - pos != n:
            raise SparseTileEncodingError("dense payload length mismatch")
        for i in range(n):
            value = _signed(data[pos + i])
            if value != 0:
                count += 1
                yield i, value
    elif fmt == FORMAT_BITMAP:
        bitmap_len = (n + 7) // 8
        if len(data) - pos != bitmap_len + nnz:
            raise SparseTileEncodingError("bitmap payload length mismatch")
        bitmap = data[pos : pos + bitmap_len]
        if n % 8 and bitmap[-1] >> (n % 8):
            raise SparseTileEncodingError("nonzero bitmap padding bits")
        values = data[pos + bitmap_len :]
        vi = 0
        for i in range(n):
            if bitmap[i // 8] >> (i % 8) & 1:
                value = _signed(values[vi])
                vi += 1
                if value == 0:
                    raise SparseTileEncodingError("zero value in bitmap payload")
                count += 1
                yield i, value
    elif fmt == FORMAT_DELTA:
        prev = -1
        while pos < len(data):
            gap, pos = _decode_varint(data, pos)
            if pos >= len(data):
                raise SparseTileEncodingError("truncated delta value")
            value = _signed(data[pos])
            pos += 1
            if value == 0:
                raise SparseTileEncodingError("zero value in delta payload")
            index = prev + 1 + gap
            if index >= n:
                raise SparseTileEncodingError("delta index out of range")
            prev = index
            count += 1
            yield index, value
    else:  # FORMAT_RLE
        prev_end = 0
        first = True
        while pos < len(data):
            gap, pos = _decode_varint(data, pos)
            run_len, pos = _decode_varint(data, pos)
            if run_len == 0:
                raise SparseTileEncodingError("zero-length run")
            if not first and gap == 0:
                raise SparseTileEncodingError("adjacent runs must merge")
            first = False
            start = prev_end + gap
            if start + run_len > n:
                raise SparseTileEncodingError("run exceeds tile length")
            if pos + run_len > len(data):
                raise SparseTileEncodingError("truncated run values")
            for j in range(run_len):
                value = _signed(data[pos + j])
                if value == 0:
                    raise SparseTileEncodingError("zero value in rle payload")
                count += 1
                yield start + j, value
            pos += run_len
            prev_end = start + run_len
    if count != nnz:
        raise SparseTileEncodingError(
            f"nnz mismatch: header says {nnz}, payload has {count}"
        )


def iter_nonzeros(
    data: bytes, *, enabled: bool = False
) -> Iterator[Tuple[int, int]]:
    """Yield ``(index, code)`` pairs from the encoded form, in order.

    The dense tile is never materialized.  Header errors raise
    immediately; payload corruption raises during iteration.
    """
    _require_enabled(enabled)
    fmt, n, nnz, pos = _parse_header(data)
    return _iter_nonzeros_parsed(bytes(data), fmt, n, nnz, pos)


def decode_tile(data: bytes, *, enabled: bool = False) -> List[int]:
    """Decode exactly; any corruption raises with no partial result."""
    _require_enabled(enabled)
    fmt, n, nnz, pos = _parse_header(data)
    out = [0] * n
    for index, value in _iter_nonzeros_parsed(bytes(data), fmt, n, nnz, pos):
        out[index] = value
    return out


def sparse_dot(
    data: bytes, x: Sequence[float], *, enabled: bool = False
) -> float:
    """Dot product of the encoded tile with ``x``, without densifying.

    Only nonzero positions of ``x`` are touched.  ``x`` must have the
    tile's length and contain finite, non-bool numbers.
    """
    _require_enabled(enabled)
    fmt, n, nnz, pos = _parse_header(data)
    if isinstance(x, (str, bytes, bytearray)) or not isinstance(x, Sequence):
        raise SparseTileEncodingError("x must be a sequence of numbers")
    if len(x) != n:
        raise SparseTileEncodingError(
            f"x length {len(x)} != tile length {n}"
        )
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SparseTileEncodingError(f"x entry is not a number: {v!r}")
        if not math.isfinite(v):
            raise SparseTileEncodingError("x entry is not finite")
    total = 0.0
    for index, value in _iter_nonzeros_parsed(bytes(data), fmt, n, nnz, pos):
        total += value * x[index]
    return total


def bits_per_weight(data: bytes, *, enabled: bool = False) -> float:
    """Stored bits per code position, header included."""
    _require_enabled(enabled)
    _, n, _, _ = _parse_header(data)
    return 8.0 * len(data) / n
