"""MSE-optimal per-group clipping for symmetric weight quantization.

Opt-in, fail-closed, stdlib only. Nothing imports this module by
default; every entry point requires ``enabled=True`` exactly (``1``
does not count) and the default path of the project is unchanged.

Gap this fills: the queued quantization slices scale each group by its
maximum absolute value (minmax RTN) or migrate difficulty between
weights and activations (AWQ-style scaling, SmoothQuant, GPTQ error
feedback, Wanda pruning, ternary/MX/KIVI codecs). None of them asks
the elementary question minmax gets wrong on heavy-tailed groups:
*should the largest weights be clipped so the other ``group_size - 1``
weights get a finer step?* Night47's manifest records "sem clipping
otimo" and night48's records that optimal clipping "fecharia boa
parte do gap" against its weak RTN baseline. This slice is that
missing piece, isolated so its effect is measurable on its own:

- Per row-group, search a clip ratio ``alpha`` in
  ``[alpha_min, 1.0]`` (deterministic grid, ``alpha = 1.0`` always a
  candidate) minimizing the exact squared error of the stored codes
  on the actual weights being encoded -- optionally weighted per
  column by calibration activation second moments, which turns the
  objective into a proxy for output error.
- Because ``alpha = 1.0`` (plain minmax) is always in the grid, the
  in-sample objective can never be worse than minmax. That is a
  construction guarantee about the *objective*, not a quality claim:
  clipped outlier weights carry larger individual error, and a
  calibration-weighted objective can lose under activation shift.
  Both are measured in the benchmark, not hidden.
- The stored format is byte-identical in size to minmax with the same
  bits/grouping: packed signed codes plus one fp32 scale per group.
  ``alpha`` itself is not stored (the scale already encodes it); it
  is returned in the encode report for audit. Clipping therefore
  costs zero extra bytes -- only encode-time search.

Wire format: magic ``OCQ1`` + unsigned LEB128 ``rows`` + ``cols`` +
1 byte ``bits`` + LEB128 ``group_size`` + LEB128 ``ngroups`` +
``ngroups`` little-endian fp32 scales + LSB-first packed codes.
Codes are symmetric in ``[-qmax, qmax]`` with
``qmax = 2**(bits-1) - 1``, stored offset by ``+qmax``; the packed
value ``2**bits - 1`` is therefore invalid and rejected on decode.
Scales are rounded to fp32 *before* codes and errors are computed,
so encode, decode and matvec all see exactly the stored scale.
A zero group stores scale ``0.0`` and all-zero codes; decode rejects
a zero scale with any nonzero code. Decoding is canonical and
fail-closed: bad magic, non-minimal varints, inconsistent
``ngroups``, truncated/trailing bytes, non-finite or negative
scales, invalid packed codes and nonzero padding bits all raise
:class:`OptimalClipQuantError` with no partial result.

``matvec`` consumes the encoded form group by group without
materializing the dequantized matrix.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Sequence, Tuple

__all__ = [
    "OptimalClipQuantError",
    "MAGIC",
    "MAX_ELEMENTS",
    "candidate_alphas",
    "encode_matrix",
    "decode_matrix",
    "matvec",
    "encoded_size",
]

MAGIC = b"OCQ1"
MAX_ELEMENTS = 1 << 22
_MIN_BITS, _MAX_BITS = 2, 8
_MAX_GRID_STEPS = 201


class OptimalClipQuantError(ValueError):
    """Raised on any invalid input or non-canonical encoded blob."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise OptimalClipQuantError("opt-in required: enabled=True exactly")


def _check_int(name: str, value: object, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise OptimalClipQuantError(f"{name} must be an int")
    if not lo <= value <= hi:
        raise OptimalClipQuantError(f"{name} must be in [{lo}, {hi}]")
    return value


def _finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OptimalClipQuantError(f"{name} must be a real number")
    out = float(value)
    if not math.isfinite(out):
        raise OptimalClipQuantError(f"{name} must be finite")
    return out


def candidate_alphas(alpha_min: float = 0.5, grid_steps: int = 26,
                     *, enabled: bool = False) -> List[float]:
    """Deterministic clip-ratio grid, always ending exactly at 1.0."""
    _require_enabled(enabled)
    alpha_min = _finite_float("alpha_min", alpha_min)
    if not 0.05 <= alpha_min <= 1.0:
        raise OptimalClipQuantError("alpha_min must be in [0.05, 1.0]")
    grid_steps = _check_int("grid_steps", grid_steps, 2, _MAX_GRID_STEPS)
    if alpha_min == 1.0:
        return [1.0]
    alphas = [alpha_min + (1.0 - alpha_min) * i / (grid_steps - 1)
              for i in range(grid_steps)]
    alphas[-1] = 1.0
    return alphas


def _validate_matrix(matrix: Sequence[Sequence[float]]) -> List[List[float]]:
    if isinstance(matrix, (str, bytes)) or not isinstance(matrix, Sequence):
        raise OptimalClipQuantError("matrix must be a sequence of rows")
    if len(matrix) == 0:
        raise OptimalClipQuantError("matrix must be non-empty")
    rows: List[List[float]] = []
    cols = None
    for r, row in enumerate(matrix):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise OptimalClipQuantError(f"row {r} must be a sequence")
        if cols is None:
            cols = len(row)
            if cols == 0:
                raise OptimalClipQuantError("matrix rows must be non-empty")
        elif len(row) != cols:
            raise OptimalClipQuantError("matrix must be rectangular")
        rows.append([_finite_float(f"matrix[{r}][{c}]", v)
                     for c, v in enumerate(row)])
    assert cols is not None
    if len(rows) * cols > MAX_ELEMENTS:
        raise OptimalClipQuantError("matrix exceeds MAX_ELEMENTS")
    return rows


def _validate_column_weights(column_weights, cols: int) -> List[float]:
    if column_weights is None:
        return [1.0] * cols
    if isinstance(column_weights, (str, bytes)) or \
            not isinstance(column_weights, Sequence):
        raise OptimalClipQuantError("column_weights must be a sequence")
    if len(column_weights) != cols:
        raise OptimalClipQuantError("column_weights length must equal cols")
    weights = [_finite_float(f"column_weights[{i}]", v)
               for i, v in enumerate(column_weights)]
    if any(w < 0.0 for w in weights):
        raise OptimalClipQuantError("column_weights must be >= 0")
    if not any(w > 0.0 for w in weights):
        raise OptimalClipQuantError("column_weights must not be all zero")
    return weights


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _quantize_group(values: List[float], weights: List[float],
                    alphas: List[float], qmax: int):
    """Return (scale_f32, codes, alpha, weighted_sse, clipped_count).

    Alphas are tried from 1.0 downwards and a candidate only replaces
    the incumbent on a strictly smaller objective, so exact ties keep
    the largest alpha (least clipping).
    """
    max_abs = max(abs(v) for v in values)
    if max_abs == 0.0:
        return 0.0, [0] * len(values), 1.0, 0.0, 0
    best = None
    for alpha in reversed(alphas):
        scale = _f32(alpha * max_abs / qmax)
        if scale == 0.0 or not math.isfinite(scale):
            raise OptimalClipQuantError(
                "group scale underflows/overflows fp32; refusing to encode")
        inv = 1.0 / scale
        sse = 0.0
        codes = []
        for v, w in zip(values, weights):
            code = int(round(v * inv))
            if code > qmax:
                code = qmax
            elif code < -qmax:
                code = -qmax
            codes.append(code)
            err = v - code * scale
            sse += w * err * err
        if best is None or sse < best[3]:
            # True saturation: rounding would exceed qmax. (At alpha=1
            # the group max rounds to exactly qmax and is not clipped,
            # fp32 scale rounding notwithstanding.)
            clipped = sum(1 for v in values
                          if abs(v) > (qmax + 0.5) * scale)
            best = (scale, codes, alpha, sse, clipped)
    assert best is not None
    return best


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _decode_varint(blob: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(blob):
            raise OptimalClipQuantError("truncated varint")
        byte = blob[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            break
        shift += 7
        if shift > 63:
            raise OptimalClipQuantError("varint too long")
    if _encode_varint(result) != blob[start:pos]:
        raise OptimalClipQuantError("non-canonical (non-minimal) varint")
    return result, pos


def encoded_size(rows: int, cols: int, bits: int, group_size: int,
                 *, enabled: bool = False) -> int:
    """Exact blob length for a shape, without encoding anything."""
    _require_enabled(enabled)
    rows = _check_int("rows", rows, 1, MAX_ELEMENTS)
    cols = _check_int("cols", cols, 1, MAX_ELEMENTS)
    bits = _check_int("bits", bits, _MIN_BITS, _MAX_BITS)
    group_size = _check_int("group_size", group_size, 1, MAX_ELEMENTS)
    if rows * cols > MAX_ELEMENTS:
        raise OptimalClipQuantError("shape exceeds MAX_ELEMENTS")
    ngroups = rows * math.ceil(cols / group_size)
    header = (len(MAGIC) + len(_encode_varint(rows))
              + len(_encode_varint(cols)) + 1
              + len(_encode_varint(group_size))
              + len(_encode_varint(ngroups)))
    return header + 4 * ngroups + math.ceil(rows * cols * bits / 8)


def encode_matrix(matrix: Sequence[Sequence[float]], *, bits: int = 4,
                  group_size: int = 64, alpha_min: float = 0.5,
                  grid_steps: int = 26, column_weights=None,
                  enabled: bool = False) -> Tuple[bytes, Dict]:
    """Encode a matrix; returns (blob, audit report).

    ``alpha_min=1.0`` reproduces plain minmax RTN in the identical
    format, which is the honest same-bytes baseline.
    """
    _require_enabled(enabled)
    bits = _check_int("bits", bits, _MIN_BITS, _MAX_BITS)
    group_size = _check_int("group_size", group_size, 1, MAX_ELEMENTS)
    rows_data = _validate_matrix(matrix)
    rows, cols = len(rows_data), len(rows_data[0])
    weights = _validate_column_weights(column_weights, cols)
    alphas = candidate_alphas(alpha_min, grid_steps, enabled=True)
    qmax = (1 << (bits - 1)) - 1
    groups_per_row = math.ceil(cols / group_size)
    ngroups = rows * groups_per_row

    scales: List[float] = []
    packed_values: List[int] = []
    report_alphas: List[float] = []
    total_sse = 0.0
    weighted_sse = 0.0
    max_abs_error = 0.0
    clipped_total = 0
    for row in rows_data:
        for g in range(groups_per_row):
            lo = g * group_size
            hi = min(lo + group_size, cols)
            values = row[lo:hi]
            scale, codes, alpha, wsse, clipped = _quantize_group(
                values, weights[lo:hi], alphas, qmax)
            scales.append(scale)
            report_alphas.append(alpha)
            clipped_total += clipped
            weighted_sse += wsse
            for v, code in zip(values, codes):
                err = v - code * scale
                total_sse += err * err
                if abs(err) > max_abs_error:
                    max_abs_error = abs(err)
                packed_values.append(code + qmax)

    header = (MAGIC + _encode_varint(rows) + _encode_varint(cols)
              + bytes([bits]) + _encode_varint(group_size)
              + _encode_varint(ngroups))
    scale_bytes = b"".join(struct.pack("<f", s) for s in scales)
    payload = bytearray(math.ceil(len(packed_values) * bits / 8))
    bit_pos = 0
    for value in packed_values:
        byte_i, bit_i = divmod(bit_pos, 8)
        payload[byte_i] |= (value << bit_i) & 0xFF
        if bit_i + bits > 8:
            payload[byte_i + 1] |= value >> (8 - bit_i)
        bit_pos += bits
    blob = header + scale_bytes + bytes(payload)
    report = {
        "rows": rows, "cols": cols, "bits": bits,
        "group_size": group_size, "ngroups": ngroups,
        "encoded_bytes": len(blob),
        "bits_per_weight": 8.0 * len(blob) / (rows * cols),
        "alphas": report_alphas,
        "mean_alpha": math.fsum(report_alphas) / len(report_alphas),
        "min_alpha": min(report_alphas),
        "clipped_count": clipped_total,
        "mse": total_sse / (rows * cols),
        "weighted_mse": weighted_sse / (rows * cols),
        "max_abs_error": max_abs_error,
        "search_evaluations": rows * cols * len(alphas),
    }
    return blob, report


def _parse_blob(blob: bytes):
    if not isinstance(blob, (bytes, bytearray)):
        raise OptimalClipQuantError("blob must be bytes")
    blob = bytes(blob)
    if len(blob) < len(MAGIC) + 5 or blob[:len(MAGIC)] != MAGIC:
        raise OptimalClipQuantError("bad magic")
    pos = len(MAGIC)
    rows, pos = _decode_varint(blob, pos)
    cols, pos = _decode_varint(blob, pos)
    if pos >= len(blob):
        raise OptimalClipQuantError("truncated header")
    bits = blob[pos]
    pos += 1
    group_size, pos = _decode_varint(blob, pos)
    ngroups, pos = _decode_varint(blob, pos)
    if rows < 1 or cols < 1 or rows * cols > MAX_ELEMENTS:
        raise OptimalClipQuantError("shape out of range")
    if not _MIN_BITS <= bits <= _MAX_BITS:
        raise OptimalClipQuantError("bits out of range")
    if group_size < 1 or group_size > MAX_ELEMENTS:
        raise OptimalClipQuantError("group_size out of range")
    if ngroups != rows * math.ceil(cols / group_size):
        raise OptimalClipQuantError("ngroups inconsistent with shape")
    expected = pos + 4 * ngroups + math.ceil(rows * cols * bits / 8)
    if len(blob) != expected:
        raise OptimalClipQuantError(
            "blob length mismatch (truncated or trailing bytes)")
    scales = list(struct.unpack_from(f"<{ngroups}f", blob, pos))
    pos += 4 * ngroups
    for s in scales:
        if not math.isfinite(s) or s < 0.0:
            raise OptimalClipQuantError("scale must be finite and >= 0")
    payload = blob[pos:]
    total_bits = rows * cols * bits
    if total_bits % 8:
        padding = payload[-1] >> (total_bits % 8)
        if padding:
            raise OptimalClipQuantError("nonzero padding bits")
    qmax = (1 << (bits - 1)) - 1
    invalid = (1 << bits) - 1
    codes: List[int] = []
    bit_pos = 0
    mask = invalid
    for _ in range(rows * cols):
        byte_i, bit_i = divmod(bit_pos, 8)
        value = payload[byte_i] >> bit_i
        if bit_i + bits > 8:
            value |= payload[byte_i + 1] << (8 - bit_i)
        value &= mask
        if value == invalid:
            raise OptimalClipQuantError("invalid packed code value")
        codes.append(value - qmax)
        bit_pos += bits
    groups_per_row = math.ceil(cols / group_size)
    for r in range(rows):
        for g in range(groups_per_row):
            if scales[r * groups_per_row + g] == 0.0:
                lo = r * cols + g * group_size
                hi = r * cols + min((g + 1) * group_size, cols)
                if any(codes[lo:hi]):
                    raise OptimalClipQuantError(
                        "zero scale with nonzero codes")
    return rows, cols, bits, group_size, scales, codes


def decode_matrix(blob: bytes, *, enabled: bool = False) -> List[List[float]]:
    """Decode to the dequantized matrix (code * stored fp32 scale)."""
    _require_enabled(enabled)
    rows, cols, _bits, group_size, scales, codes = _parse_blob(blob)
    groups_per_row = math.ceil(cols / group_size)
    out: List[List[float]] = []
    for r in range(rows):
        row = []
        for c in range(cols):
            scale = scales[r * groups_per_row + c // group_size]
            row.append(codes[r * cols + c] * scale)
        out.append(row)
    return out


def matvec(blob: bytes, x: Sequence[float], *,
           enabled: bool = False) -> List[float]:
    """Encoded matrix times vector, group by group, ``math.fsum`` rows."""
    _require_enabled(enabled)
    rows, cols, _bits, group_size, scales, codes = _parse_blob(blob)
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence):
        raise OptimalClipQuantError("x must be a sequence")
    if len(x) != cols:
        raise OptimalClipQuantError("x length must equal cols")
    xv = [_finite_float(f"x[{i}]", v) for i, v in enumerate(x)]
    groups_per_row = math.ceil(cols / group_size)
    out = []
    for r in range(rows):
        terms = []
        for c in range(cols):
            scale = scales[r * groups_per_row + c // group_size]
            terms.append(codes[r * cols + c] * scale * xv[c])
        out.append(math.fsum(terms))
    return out
