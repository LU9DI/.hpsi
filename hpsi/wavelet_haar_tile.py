"""Opt-in reversible integer Haar wavelet coding for quantized code tiles.

Standalone reference slice (stdlib only, nothing imports this by default).

Idea: neighbouring quantized codes along a weight row are often equal or
close.  A multi-level integer Haar transform (lifting form) turns such a
row into a short approximation segment plus detail coefficients that are
frequently zero.  The transform is *exactly* reversible over the integers
(no rounding loss): for a pair ``(a, b)``

    d = b - a
    s = a + floor(d / 2)

and inversely ``a = s - floor(d / 2)``, ``b = a + d``.  Approximation
coefficients stay inside the input byte range ``[0, 255]`` and details
inside ``[-255, 255]`` at every level, which the decoder enforces.

Four payload modes are costed exactly and the smallest wins in ``auto``:

- ``RAW``    -- the codes themselves (fallback; never worse than raw
  plus the fixed header, so uncorrelated tiles pay only the header).
- ``VARINT`` -- every coefficient as canonical zigzag varint.
- ``SPARSE`` -- approximation bytes raw, a bitmap of the nonzero
  details, then zigzag varints for those details only.
- ``SPARSE_GAP`` -- same, but nonzero positions as gap varints instead
  of a bitmap (wins when nonzero details are very few).

This is lossless coding of already-quantized codes: it changes no
weight value and makes no quality claim.  It composes *before* an
entropy coder (rANS/Huffman in main) and is distinct from Hadamard
rotation (spec 075, changes the basis of values before quantization),
from sparse-tile encoding (night55, encodes zero *codes*, not zero
*details* of a transform) and from delta patching (night60, difference
between two checkpoints, not within one tile).

Fail-closed: strict opt-in (``enabled=True`` exactly), strict types,
caps, canonical varints, bitmap padding must be zero, coefficient
ranges enforced, CRC-32 of the original codes in the header, and any
truncation/trailing/corruption raises instead of returning partial data.
"""

from __future__ import annotations

import math
import struct
import zlib
from collections import Counter
from dataclasses import dataclass

MAGIC = b"HPSIWH1\x00"
_HEADER = struct.Struct(">8sBBIII I".replace(" ", ""))
MAX_CODES = 1 << 20          # 1 Mi codes per tile (reference cap)
MAX_LEVELS = 16

MODE_RAW = 0
MODE_VARINT = 1
MODE_SPARSE = 2
MODE_SPARSE_GAP = 3
_MODE_NAMES = {MODE_RAW: "raw", MODE_VARINT: "varint", MODE_SPARSE: "sparse",
               MODE_SPARSE_GAP: "sparse_gap"}


class WaveletError(ValueError):
    """Raised for any invalid input or corrupt payload (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise WaveletError("opt-in required: pass enabled=True exactly")


def _validate_codes(codes: object) -> bytes:
    if isinstance(codes, (bytes, bytearray)):
        data = bytes(codes)
    elif isinstance(codes, (list, tuple)):
        for v in codes:
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 255:
                raise WaveletError("codes must be ints in [0, 255]")
        data = bytes(codes)
    else:
        raise WaveletError("codes must be bytes or a sequence of ints in [0, 255]")
    if len(data) > MAX_CODES:
        raise WaveletError(f"tile exceeds cap of {MAX_CODES} codes")
    return data


def _validate_shape(n: int, row_len: object, levels: object) -> tuple[int, int]:
    if isinstance(row_len, bool) or not isinstance(row_len, int):
        raise WaveletError("row_len must be an int")
    if isinstance(levels, bool) or not isinstance(levels, int):
        raise WaveletError("levels must be an int")
    if n == 0:
        if row_len not in (0, 1) or levels != 0:
            raise WaveletError("empty tile requires row_len in (0, 1) and levels=0")
        return 1, 0
    if row_len < 1 or row_len > n or n % row_len != 0:
        raise WaveletError("row_len must divide the tile length")
    max_levels = row_len.bit_length() - 1 if row_len > 1 else 0
    # Odd lengths are supported, so one extra level is usable while the
    # approximation segment still has >= 2 elements; cap conservatively.
    if levels < 0 or levels > min(MAX_LEVELS, max_levels + 1):
        raise WaveletError("levels out of range for row_len")
    if levels > 0 and row_len < 2:
        raise WaveletError("levels > 0 requires row_len >= 2")
    return row_len, levels


# ---------------------------------------------------------------- transform

def _forward_row(row: list[int], levels: int) -> tuple[list[int], list[int]]:
    """Return (approximation, details) with details coarsest-first."""
    approx = list(row)
    detail_blocks: list[list[int]] = []
    for _ in range(levels):
        if len(approx) < 2:
            break
        nxt: list[int] = []
        details: list[int] = []
        i = 0
        while i + 1 < len(approx):
            a, b = approx[i], approx[i + 1]
            d = b - a
            nxt.append(a + (d // 2))  # floor division, exact inverse below
            details.append(d)
            i += 2
        if i < len(approx):           # odd tail passes through as approx
            nxt.append(approx[i])
        detail_blocks.append(details)
        approx = nxt
    details_all: list[int] = []
    for block in reversed(detail_blocks):
        details_all.extend(block)
    return approx, details_all


def _inverse_row(approx: list[int], details: list[int], row_len: int,
                 levels: int) -> list[int]:
    # Segment sizes per level, finest last in forward order.
    sizes = []
    size = row_len
    for _ in range(levels):
        if size < 2:
            break
        sizes.append(size)
        size = (size + 1) // 2
    if len(approx) != size:
        raise WaveletError("approximation segment size mismatch")
    if len(details) != row_len - size:
        raise WaveletError("detail segment size mismatch")
    # details are coarsest-first; consume from the end level by level.
    blocks: list[list[int]] = []
    pos = len(details)
    for seg in sizes:                       # finest first here
        count = seg // 2
        pos -= count
        blocks.append(details[pos:pos + count])
    blocks.reverse()                        # now coarsest first
    cur = list(approx)
    for seg, block in zip(reversed(sizes), blocks):
        out: list[int] = []
        pairs = seg // 2
        for j in range(pairs):
            s, d = cur[j], block[j]
            a = s - (d // 2)
            b = a + d
            if not (0 <= a <= 255 and 0 <= b <= 255):
                raise WaveletError("reconstructed code out of byte range")
            out.append(a)
            out.append(b)
        if seg % 2:
            tail = cur[pairs]
            if not 0 <= tail <= 255:
                raise WaveletError("reconstructed code out of byte range")
            out.append(tail)
        if len(out) != seg:
            raise WaveletError("inverse segment size mismatch")
        cur = out
    if len(cur) != row_len:
        raise WaveletError("inverse row length mismatch")
    return cur


def _transform(data: bytes, row_len: int, levels: int) -> tuple[list[int], list[int]]:
    approx_all: list[int] = []
    details_all: list[int] = []
    for off in range(0, len(data), row_len):
        approx, details = _forward_row(list(data[off:off + row_len]), levels)
        approx_all.extend(approx)
        details_all.extend(details)
    return approx_all, details_all


# ------------------------------------------------------------------ varints

def _zigzag(v: int) -> int:
    return (v << 1) if v >= 0 else ((-v << 1) - 1)


def _unzigzag(u: int) -> int:
    return (u >> 1) if u % 2 == 0 else -((u + 1) >> 1)


def _encode_varint(u: int) -> bytes:
    out = bytearray()
    while True:
        byte = u & 0x7F
        u >>= 7
        if u:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


class _Reader:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.pos = 0

    def take(self, count: int) -> bytes:
        if count < 0 or self.pos + count > len(self.payload):
            raise WaveletError("truncated payload")
        chunk = self.payload[self.pos:self.pos + count]
        self.pos += count
        return chunk

    def varint(self) -> int:
        start = self.pos
        value = 0
        shift = 0
        while True:
            if self.pos >= len(self.payload):
                raise WaveletError("truncated varint")
            byte = self.payload[self.pos]
            self.pos += 1
            value |= (byte & 0x7F) << shift
            if not byte & 0x80:
                break
            shift += 7
            if shift > 28:
                raise WaveletError("varint too long")
        # Canonical form: re-encoding must reproduce the same bytes.
        if _encode_varint(value) != self.payload[start:self.pos]:
            raise WaveletError("non-canonical varint")
        return value

    def finish(self) -> None:
        if self.pos != len(self.payload):
            raise WaveletError("trailing bytes in payload")


# -------------------------------------------------------------------- codec

@dataclass(frozen=True)
class EncodedTile:
    blob: bytes
    mode: str
    original_bytes: int
    encoded_bytes: int
    ratio: float
    approx_count: int
    detail_count: int
    nonzero_details: int
    downloaded_bytes: int = 0


@dataclass(frozen=True)
class TilePlan:
    sizes: dict          # mode name -> exact encoded size incl. header
    best_mode: str
    best_ratio: float
    within_budget: bool
    zero_detail_fraction: float
    downloaded_bytes: int = 0


def _payloads(data: bytes, row_len: int, levels: int):
    approx, details = _transform(data, row_len, levels)
    raw = data
    varint = b"".join(_encode_varint(_zigzag(v)) for v in approx + details)
    bitmap = bytearray((len(details) + 7) // 8)
    sparse_parts = [bytes(approx)]
    nonzero = 0
    for i, d in enumerate(details):
        if d != 0:
            bitmap[i >> 3] |= 1 << (i & 7)
            nonzero += 1
    sparse_parts.append(bytes(bitmap))
    sparse_parts.extend(_encode_varint(_zigzag(d)) for d in details if d != 0)
    sparse = b"".join(sparse_parts)
    gap_parts = [bytes(approx), _encode_varint(nonzero)]
    cursor = -1
    for i, d in enumerate(details):
        if d != 0:
            gap_parts.append(_encode_varint(i - cursor))
            gap_parts.append(_encode_varint(_zigzag(d)))
            cursor = i
    sparse_gap = b"".join(gap_parts)
    return approx, details, nonzero, {MODE_RAW: raw, MODE_VARINT: varint,
                                      MODE_SPARSE: sparse,
                                      MODE_SPARSE_GAP: sparse_gap}


def plan_tile(codes, *, row_len: int, levels: int = 4,
              budget_ratio: float = 1.0, enabled: bool = False) -> TilePlan:
    """Exact encoded sizes per mode, before committing to encode."""
    _require_enabled(enabled)
    if isinstance(budget_ratio, bool) or not isinstance(budget_ratio, (int, float)) \
            or not math.isfinite(budget_ratio) or budget_ratio <= 0:
        raise WaveletError("budget_ratio must be a positive finite number")
    data = _validate_codes(codes)
    row_len, levels = _validate_shape(len(data), row_len, levels)
    _, details, nonzero, payloads = _payloads(data, row_len, levels)
    sizes = {_MODE_NAMES[m]: _HEADER.size + len(p) for m, p in payloads.items()}
    best_mode = min(sizes, key=lambda k: (sizes[k], k))
    best_ratio = sizes[best_mode] / len(data) if data else 1.0
    return TilePlan(
        sizes=sizes, best_mode=best_mode, best_ratio=best_ratio,
        within_budget=best_ratio <= budget_ratio,
        zero_detail_fraction=(1.0 - nonzero / len(details)) if details else 0.0)


def encode_tile(codes, *, row_len: int, levels: int = 4, mode: str = "auto",
                enabled: bool = False) -> EncodedTile:
    _require_enabled(enabled)
    if mode not in ("auto", "raw", "varint", "sparse", "sparse_gap"):
        raise WaveletError("mode must be auto/raw/varint/sparse/sparse_gap")
    data = _validate_codes(codes)
    row_len, levels = _validate_shape(len(data), row_len, levels)
    approx, details, nonzero, payloads = _payloads(data, row_len, levels)
    if mode == "auto":
        chosen = min(payloads, key=lambda m: (len(payloads[m]), m))
    else:
        chosen = {v: k for k, v in _MODE_NAMES.items()}[mode]
    payload = payloads[chosen]
    header = _HEADER.pack(MAGIC, chosen, levels, row_len, len(data),
                          len(payload), zlib.crc32(data) & 0xFFFFFFFF)
    blob = header + payload
    return EncodedTile(
        blob=blob, mode=_MODE_NAMES[chosen], original_bytes=len(data),
        encoded_bytes=len(blob),
        ratio=(len(blob) / len(data)) if data else 1.0,
        approx_count=len(approx), detail_count=len(details),
        nonzero_details=nonzero)


def decode_tile(blob, *, enabled: bool = False) -> bytes:
    _require_enabled(enabled)
    if not isinstance(blob, (bytes, bytearray)):
        raise WaveletError("blob must be bytes")
    blob = bytes(blob)
    if len(blob) < _HEADER.size:
        raise WaveletError("truncated header")
    magic, mode, levels, row_len, n, payload_len, crc = _HEADER.unpack(
        blob[:_HEADER.size])
    if magic != MAGIC:
        raise WaveletError("bad magic")
    if mode not in _MODE_NAMES:
        raise WaveletError("unknown mode")
    if n > MAX_CODES:
        raise WaveletError("declared length exceeds cap")
    if len(blob) != _HEADER.size + payload_len:
        raise WaveletError("payload length mismatch (truncated or trailing)")
    row_len, levels = _validate_shape(n, row_len, levels)
    payload = blob[_HEADER.size:]
    reader = _Reader(payload)

    if mode == MODE_RAW:
        data = reader.take(n)
        reader.finish()
    else:
        rows = n // row_len if n else 0
        # Approximation count per row from the level schedule.
        size = row_len
        for _ in range(levels):
            if size < 2:
                break
            size = (size + 1) // 2
        approx_per_row = size
        detail_per_row = row_len - size
        approx_total = rows * approx_per_row
        detail_total = rows * detail_per_row
        if mode == MODE_VARINT:
            coeffs = [_unzigzag(reader.varint())
                      for _ in range(approx_total + detail_total)]
            reader.finish()
            approx, details = coeffs[:approx_total], coeffs[approx_total:]
        elif mode == MODE_SPARSE_GAP:
            approx = list(reader.take(approx_total))
            count = reader.varint()
            if count > detail_total:
                raise WaveletError("sparse_gap count exceeds detail segment")
            details = [0] * detail_total
            cursor = -1
            for _ in range(count):
                gap = reader.varint()
                if gap < 1:
                    raise WaveletError("sparse_gap gap must be >= 1")
                cursor += gap
                if cursor >= detail_total:
                    raise WaveletError("sparse_gap position out of range")
                d = _unzigzag(reader.varint())
                if d == 0:
                    raise WaveletError("sparse_gap detail marked nonzero is zero")
                details[cursor] = d
            reader.finish()
        else:
            approx = list(reader.take(approx_total))
            bitmap = reader.take((detail_total + 7) // 8)
            if detail_total % 8 and bitmap:
                padding_mask = 0xFF << (detail_total % 8)
                if bitmap[-1] & padding_mask:
                    raise WaveletError("nonzero bitmap padding bits")
            details = []
            for i in range(detail_total):
                if bitmap[i >> 3] >> (i & 7) & 1:
                    d = _unzigzag(reader.varint())
                    if d == 0:
                        raise WaveletError("sparse detail marked nonzero is zero")
                    details.append(d)
                else:
                    details.append(0)
            reader.finish()
        for v in approx:
            if not 0 <= v <= 255:
                raise WaveletError("approximation coefficient out of range")
        for d in details:
            if not -255 <= d <= 255:
                raise WaveletError("detail coefficient out of range")
        out = bytearray()
        for r in range(rows):
            a = approx[r * approx_per_row:(r + 1) * approx_per_row]
            d = details[r * detail_per_row:(r + 1) * detail_per_row]
            out.extend(_inverse_row(a, d, row_len, levels))
        data = bytes(out)

    if len(data) != n:
        raise WaveletError("decoded length mismatch")
    if zlib.crc32(data) & 0xFFFFFFFF != crc:
        raise WaveletError("CRC mismatch: payload corrupt, discard output")
    return data


def coefficient_stats(codes, *, row_len: int, levels: int = 4,
                      enabled: bool = False) -> dict:
    """Descriptive stats only; entropy here is an estimate, not a size."""
    _require_enabled(enabled)
    data = _validate_codes(codes)
    row_len, levels = _validate_shape(len(data), row_len, levels)
    approx, details = _transform(data, row_len, levels)
    coeffs = approx + details
    entropy = 0.0
    if coeffs:
        total = len(coeffs)
        entropy = -sum((c / total) * math.log2(c / total)
                       for c in Counter(coeffs).values())
    return {
        "codes": len(data),
        "approx_count": len(approx),
        "detail_count": len(details),
        "zero_detail_fraction": (
            sum(1 for d in details if d == 0) / len(details)) if details else 0.0,
        "max_abs_detail": max((abs(d) for d in details), default=0),
        "coeff_entropy_bits_estimate": entropy,
        "downloaded_bytes": 0,
    }
