"""Rounding-optimized grouped weight quantization (opt-in, fail-closed).

Opt-in, fail-closed, stdlib only. Nothing imports this module by
default; every entry point requires ``enabled=True`` exactly (``1``
does not count) and the default path of the project is unchanged.

Gap this fills: every queued quantization slice rounds each weight to
its *nearest* grid point (RTN) -- minmax, optimal clipping (night56,
which searches the scale but still rounds to nearest), AWQ/SmoothQuant
channel rescaling, ternary/MX/KIVI codecs -- or, in the GPTQ-style
slice (night43), quantizes sequentially and pushes the error into
not-yet-quantized weights, changing their values. None of them asks
the AdaRound/BRECQ question: with scales and weights fixed, should
this weight round *up* or *down* so that the layer output error over
calibration activations is smallest? Rounding errors of different
input channels partly cancel in the output sum when activations are
correlated, and nearest-rounding ignores that cancellation entirely.

Method: per row-group symmetric minmax scales (fp32, exactly as RTN,
same stored bytes). Start from RTN codes. With calibration Gram
``H = E[x x^T]`` from caller-supplied activations, the per-row output
error objective is ``d^T H d`` with ``d = dequantized - original``.
Deterministic coordinate descent: repeated passes over columns; for
each weight, the only alternative considered is the other adjacent
grid point (floor vs ceil of ``w/scale``); a flip is accepted iff it
strictly decreases the exact objective (delta evaluated in O(1) from
a maintained ``H d`` vector, O(cols) update on accept). No weight
value is modified, no scale changes, no sequential order, no inverse
transform at inference: the stored form is byte-identical in size to
RTN with the same bits/grouping and ``matvec`` consumes it group by
group without materializing the dequantized matrix
(``dense_materialized=0`` by construction).

Guarantee and its limit: the calibration objective never gets worse
than RTN (only strictly-improving flips are accepted) -- a statement
about the calibration objective, not about quality. With too little
or shifted calibration the flips overfit and held-out output error
can get worse than RTN; weight MSE can also increase while output
error decreases. Both negatives are measured in the benchmark.

Reference-implementation cap: ``cols <= 1024`` (the Gram matrix is
``cols^2``); labelled, fail-closed above it.

Wire format: magic ``ROQ1`` + unsigned LEB128 ``rows`` + ``cols`` +
1 byte ``bits`` + LEB128 ``group_size`` +
``rows * ceil(cols/group_size)`` little-endian fp32 scales +
LSB-first packed codes. Codes are symmetric in ``[-qmax, qmax]``
with ``qmax = 2**(bits-1) - 1``, stored offset by ``+qmax``; the
packed value ``2**bits - 1`` is invalid and rejected on decode.
Scales are rounded to fp32 *before* codes/objectives are computed,
so encode, decode and matvec see exactly the stored scale. A zero
group stores scale ``0.0`` and all-zero codes; decode rejects a zero
scale with any nonzero code. Decoding is canonical and fail-closed:
bad magic, non-minimal varints, invalid dimensions/bits/group size,
truncated/trailing bytes, non-finite or negative scales, invalid
packed codes and nonzero padding bits all raise
:class:`RoundingOptimizedQuantError` with no partial result.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Sequence, Tuple

MAGIC = b"ROQ1"
_MIN_BITS, _MAX_BITS = 2, 8
_MAX_COLS = 1024


class RoundingOptimizedQuantError(ValueError):
    """Raised for any invalid input or non-canonical encoding."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise RoundingOptimizedQuantError("opt-in required: enabled=True exactly")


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


def _decode_varint(data: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    start = pos
    while True:
        if pos >= len(data):
            raise RoundingOptimizedQuantError("truncated varint")
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if not byte & 0x80:
            break
        if shift > 63:
            raise RoundingOptimizedQuantError("varint too long")
    if _encode_varint(result) != data[start:pos]:
        raise RoundingOptimizedQuantError("non-minimal varint")
    return result, pos


def _validate_matrix(
    matrix: Sequence[Sequence[float]], name: str
) -> Tuple[int, int]:
    if not matrix:
        raise RoundingOptimizedQuantError(f"{name} must have at least one row")
    cols = len(matrix[0])
    if cols == 0:
        raise RoundingOptimizedQuantError(f"{name} must have at least one column")
    for row in matrix:
        if len(row) != cols:
            raise RoundingOptimizedQuantError(f"{name} must be rectangular")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RoundingOptimizedQuantError(f"{name} must contain real numbers")
            if not math.isfinite(value):
                raise RoundingOptimizedQuantError(f"{name} must be finite")
    return len(matrix), cols


def _gram(calibration: Sequence[Sequence[float]], cols: int) -> List[List[float]]:
    n = len(calibration)
    gram = [[0.0] * cols for _ in range(cols)]
    energy = 0.0
    for sample in calibration:
        for i in range(cols):
            xi = float(sample[i]) / n
            energy += xi * float(sample[i])
            row = gram[i]
            for j in range(cols):
                row[j] += xi * float(sample[j])
    if energy <= 0.0:
        raise RoundingOptimizedQuantError("calibration is degenerate (zero energy)")
    return gram


def encode(
    matrix: Sequence[Sequence[float]],
    *,
    calibration: Optional[Sequence[Sequence[float]]] = None,
    optimize: bool = True,
    bits: int = 4,
    group_size: int = 64,
    max_passes: int = 6,
    enabled: bool = False,
) -> Tuple[bytes, Dict[str, object]]:
    """Encode ``matrix``; returns ``(blob, report)``.

    ``optimize=True`` requires ``calibration`` (activation samples,
    each of length ``cols``) and runs rounding coordinate descent.
    ``optimize=False`` is plain RTN in the identical stored format,
    for direct comparison; calibration is then ignored after
    validation if supplied.
    """
    _require_enabled(enabled)
    rows, cols = _validate_matrix(matrix, "matrix")
    if cols > _MAX_COLS:
        raise RoundingOptimizedQuantError(
            f"cols > {_MAX_COLS} exceeds reference-implementation cap"
        )
    if isinstance(bits, bool) or not isinstance(bits, int) or not (
        _MIN_BITS <= bits <= _MAX_BITS
    ):
        raise RoundingOptimizedQuantError(f"bits must be int in [{_MIN_BITS},{_MAX_BITS}]")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise RoundingOptimizedQuantError("group_size must be a positive int")
    if isinstance(max_passes, bool) or not isinstance(max_passes, int) or max_passes < 1:
        raise RoundingOptimizedQuantError("max_passes must be a positive int")
    if optimize is not True and optimize is not False:
        raise RoundingOptimizedQuantError("optimize must be exactly True or False")

    gram: Optional[List[List[float]]] = None
    if calibration is not None:
        _, cal_cols = _validate_matrix(calibration, "calibration")
        if cal_cols != cols:
            raise RoundingOptimizedQuantError("calibration width must equal cols")
        gram = _gram(calibration, cols)
    if optimize and gram is None:
        raise RoundingOptimizedQuantError("optimize=True requires calibration")

    qmax = 2 ** (bits - 1) - 1
    groups_per_row = math.ceil(cols / group_size)
    scales: List[float] = []
    codes: List[int] = []
    total_flips = 0
    passes_used = 0
    objective_rtn = 0.0
    objective_final = 0.0
    sse = 0.0

    for r in range(rows):
        weights = [float(v) for v in matrix[r]]
        row_scales: List[float] = []
        row_codes = [0] * cols
        for g in range(groups_per_row):
            chunk = weights[g * group_size : (g + 1) * group_size]
            peak = max(abs(v) for v in chunk)
            scale = (
                struct.unpack("<f", struct.pack("<f", peak / qmax))[0] if peak else 0.0
            )
            row_scales.append(scale)
            for c in range(g * group_size, min((g + 1) * group_size, cols)):
                if scale:
                    row_codes[c] = max(-qmax, min(qmax, round(weights[c] / scale)))
        scales.extend(row_scales)

        if gram is not None:
            d = [
                row_codes[c] * row_scales[c // group_size] - weights[c]
                for c in range(cols)
            ]
            hd = [
                sum(gram[i][j] * d[j] for j in range(cols)) for i in range(cols)
            ]
            row_objective = sum(d[i] * hd[i] for i in range(cols))
            objective_rtn += row_objective
            if optimize:
                for _pass in range(max_passes):
                    passes_used = max(passes_used, _pass + 1)
                    changed = 0
                    for c in range(cols):
                        scale = row_scales[c // group_size]
                        if scale == 0.0:
                            continue
                        t = weights[c] / scale
                        lo, hi = math.floor(t), math.ceil(t)
                        if lo == hi:
                            continue
                        if row_codes[c] == lo:
                            alt = hi
                        elif row_codes[c] == hi:
                            alt = lo
                        else:
                            continue  # clamped at qmax: no adjacent alternative
                        if alt < -qmax or alt > qmax:
                            continue
                        delta = (alt - row_codes[c]) * scale
                        change = 2.0 * delta * hd[c] + delta * delta * gram[c][c]
                        if change < 0.0:
                            row_codes[c] = alt
                            d[c] += delta
                            for i in range(cols):
                                hd[i] += gram[i][c] * delta
                            row_objective += change
                            total_flips += 1
                            changed += 1
                    if not changed:
                        break
            objective_final += row_objective

        for c in range(cols):
            sse += (row_codes[c] * row_scales[c // group_size] - weights[c]) ** 2
            codes.append(row_codes[c] + qmax)

    header = (
        MAGIC
        + _encode_varint(rows)
        + _encode_varint(cols)
        + bytes([bits])
        + _encode_varint(group_size)
    )
    scale_bytes = b"".join(struct.pack("<f", s) for s in scales)
    packed = bytearray(math.ceil(len(codes) * bits / 8))
    for i, code in enumerate(codes):
        bit_pos = i * bits
        byte_pos, shift = divmod(bit_pos, 8)
        packed[byte_pos] |= (code << shift) & 0xFF
        if shift + bits > 8:
            packed[byte_pos + 1] |= code >> (8 - shift)

    blob = header + scale_bytes + bytes(packed)
    report: Dict[str, object] = {
        "rows": rows,
        "cols": cols,
        "bits": bits,
        "group_size": group_size,
        "optimize": optimize,
        "total_bytes": len(blob),
        "weight_mse": sse / (rows * cols),
        "flips": total_flips,
        "passes_used": passes_used,
        "calibration_objective_rtn": objective_rtn if gram is not None else None,
        "calibration_objective_final": objective_final if gram is not None else None,
        "downloaded_bytes": 0,
        "dense_materialized": 0,
    }
    return blob, report


def _parse(blob: bytes) -> Tuple[int, int, int, int, List[float], List[int]]:
    if not isinstance(blob, (bytes, bytearray)):
        raise RoundingOptimizedQuantError("blob must be bytes")
    data = bytes(blob)
    if len(data) < len(MAGIC) or data[: len(MAGIC)] != MAGIC:
        raise RoundingOptimizedQuantError("bad magic")
    pos = len(MAGIC)
    rows, pos = _decode_varint(data, pos)
    cols, pos = _decode_varint(data, pos)
    if rows < 1 or cols < 1:
        raise RoundingOptimizedQuantError("dimensions must be positive")
    if pos >= len(data):
        raise RoundingOptimizedQuantError("truncated header")
    bits = data[pos]
    pos += 1
    if not (_MIN_BITS <= bits <= _MAX_BITS):
        raise RoundingOptimizedQuantError("bits out of range")
    group_size, pos = _decode_varint(data, pos)
    if group_size < 1:
        raise RoundingOptimizedQuantError("group_size must be positive")

    groups_per_row = math.ceil(cols / group_size)
    n_scales = rows * groups_per_row
    if pos + 4 * n_scales > len(data):
        raise RoundingOptimizedQuantError("truncated scales")
    scales = list(struct.unpack(f"<{n_scales}f", data[pos : pos + 4 * n_scales]))
    pos += 4 * n_scales
    for scale in scales:
        if not math.isfinite(scale) or scale < 0.0:
            raise RoundingOptimizedQuantError("scale must be finite and >= 0")

    n_codes = rows * cols
    packed_len = math.ceil(n_codes * bits / 8)
    if pos + packed_len != len(data):
        raise RoundingOptimizedQuantError("truncated or trailing bytes")
    packed = data[pos:]
    qmax = 2 ** (bits - 1) - 1
    mask = (1 << bits) - 1
    codes: List[int] = []
    for i in range(n_codes):
        bit_pos = i * bits
        byte_pos, shift = divmod(bit_pos, 8)
        value = packed[byte_pos] >> shift
        if shift + bits > 8:
            value |= packed[byte_pos + 1] << (8 - shift)
        value &= mask
        if value > 2 * qmax:
            raise RoundingOptimizedQuantError("invalid packed code")
        codes.append(value - qmax)
    used_bits = n_codes * bits
    if used_bits % 8 and packed[-1] & (0xFF << (used_bits % 8)):
        raise RoundingOptimizedQuantError("nonzero padding bits")
    for r in range(rows):
        for g in range(groups_per_row):
            if scales[r * groups_per_row + g] == 0.0:
                start = r * cols + g * group_size
                end = min(start + group_size, (r + 1) * cols)
                if any(codes[start:end]):
                    raise RoundingOptimizedQuantError("zero scale with nonzero code")
    return rows, cols, bits, group_size, scales, codes


def decode_weights(blob: bytes, *, enabled: bool = False) -> List[List[float]]:
    """Dequantized weights (verification only; matvec avoids this)."""
    _require_enabled(enabled)
    rows, cols, _bits, group_size, scales, codes = _parse(blob)
    groups_per_row = math.ceil(cols / group_size)
    return [
        [
            codes[r * cols + c] * scales[r * groups_per_row + c // group_size]
            for c in range(cols)
        ]
        for r in range(rows)
    ]


def matvec(blob: bytes, x: Sequence[float], *, enabled: bool = False) -> List[float]:
    """``W @ x`` consuming the encoded form group by group."""
    _require_enabled(enabled)
    rows, cols, _bits, group_size, scales, codes = _parse(blob)
    if len(x) != cols:
        raise RoundingOptimizedQuantError("x length must equal cols")
    for value in x:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RoundingOptimizedQuantError("x must be real numbers")
        if not math.isfinite(value):
            raise RoundingOptimizedQuantError("x must be finite")
    groups_per_row = math.ceil(cols / group_size)
    out: List[float] = []
    for r in range(rows):
        total = 0.0
        for g in range(groups_per_row):
            scale = scales[r * groups_per_row + g]
            if scale == 0.0:
                continue
            start = g * group_size
            end = min(start + group_size, cols)
            group_sum = 0.0
            base = r * cols
            for c in range(start, end):
                group_sum += codes[base + c] * float(x[c])
            total += scale * group_sum
        out.append(total)
    return out
