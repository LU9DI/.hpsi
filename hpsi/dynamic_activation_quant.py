"""Dynamic per-token activation quantization with certified error.

Opt-in, fail-closed, stdlib only. Nothing imports this module by
default; every entry point requires ``enabled=True`` exactly (``1``
does not count) and the default path of the project is unchanged.

Gap this fills: the queued slices quantize *weights* (RTN, clipping,
AWQ, SmoothQuant's static calibration-time rescaling, GPTQ, AdaRound),
the *KV cache* (KIVI, latent KV, heavy-hitter eviction, spec 074 KV
outliers, spec 075 Hadamard KV) or *sparse weight outliers* (SpQR-style,
night35). None quantizes the *runtime activation vector of one token*
dynamically -- no calibration set, scale chosen from this token alone
-- which is the tensor that must move between layers / into a matvec
at decode time and whose per-token magnitude can shift far from any
calibration average. A static activation scale either clips a shifted
token hard or wastes codes on a quiet one; a per-token minmax scale is
hostage to the few outlier channels real activations are known for:
one channel at 30x the bulk sets the step for every other channel.

Method: for one token vector ``x`` the ``outlier_count`` largest
``|x_i|`` channels (deterministic tie-break by index) leave the bulk
and travel in an fp32 side channel (index delta + value). The bulk is
quantized symmetrically per position group; each group's scale is
chosen at runtime by an exact-MSE search over clip ratios
1.00, 0.95, ..., 0.50 of the group bulk max (clipping a little bulk
tail buys a finer step for the rest; the search evaluates the true
group MSE, clipping error included, so the chosen scale is never
worse than plain minmax on this token). Scales are rounded to fp16 and outlier values to fp32 *before*
codes and errors are computed, so encode,
decode, dequantize and matvec all see exactly the stored values.

Certificate: quantization returns the *exact* errors against the
original token (MSE, L2, max-abs) -- computed, not estimated. The
caller may pass ``max_l2_error``; if the exact L2 error exceeds it,
quantization raises and returns nothing (fail-closed: keep the exact
activation instead). ``matvec`` additionally returns a per-row output
error bound ``||W_row||_2 * ||dx||_2`` (Cauchy-Schwarz) and can gate
on it the same way. After ``decode`` the original is unknown, so the
certificate is ``None`` and any bound-gated matvec fails closed
rather than guessing. ``matvec`` streams group by group and never
materializes the dequantized activation or a copy of the weights
(``dense_materialized=0`` by construction); the weights themselves are
the caller's, in whatever form the caller already holds.

Wire format: magic ``HDAQ1`` + unsigned LEB128 ``dim`` + 1 byte
``bits`` + LEB128 ``group_size`` + LEB128 ``outlier_count`` +
``ceil(dim/group_size)`` little-endian fp16 scales + LSB-first packed
codes + outlier index deltas (LEB128, each >= 1) + fp32 outlier
values. Codes are symmetric in ``[-qmax, qmax]``,
``qmax = 2**(bits-1) - 1``, stored offset by ``+qmax``; the packed
value ``2**bits - 1`` is invalid. Outlier positions carry code 0.
Decoding is canonical and fail-closed: bad magic, non-minimal
varints, invalid dims/bits/group/outlier count, truncated/trailing
bytes, non-finite or negative scales, a zero scale with a nonzero
code, a positive scale over an all-zero group, a nonzero code at an
outlier position, non-increasing or out-of-range outlier indices,
invalid packed codes and nonzero padding bits all raise
:class:`DynamicActivationQuantError` with no partial result.

Reference caps (labelled, fail-closed above): ``dim <= 65536``,
``outlier_count < dim``. This is a reference implementation of the
format/certificate, not a kernel: no latency claim is made or implied.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

MAGIC = b"HDAQ1"
MAX_DIM = 65536
_VALID_BITS = (2, 3, 4, 8)
_CLIP_RATIOS = tuple(1.0 - 0.05 * i for i in range(11))  # 1.00 .. 0.50


class DynamicActivationQuantError(ValueError):
    """Raised on any invalid input, blob, or exceeded certificate."""


def _require_enabled(enabled):
    if enabled is not True:
        raise DynamicActivationQuantError("opt-in required: enabled=True exactly")


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _f16(v):
    try:
        out = struct.unpack("<e", struct.pack("<e", v))[0]
    except (OverflowError, struct.error) as exc:
        raise DynamicActivationQuantError("scale not representable in fp16") from exc
    if not math.isfinite(out):
        raise DynamicActivationQuantError("scale not finite in fp16")
    return out


def _f32(v):
    try:
        out = struct.unpack("<f", struct.pack("<f", v))[0]
    except (OverflowError, struct.error) as exc:
        raise DynamicActivationQuantError("value not representable in fp32") from exc
    if not math.isfinite(out):
        raise DynamicActivationQuantError("value not finite in fp32")
    return out


@dataclass(frozen=True)
class QuantizedActivation:
    dim: int
    bits: int
    group_size: int
    scales: tuple  # fp16-representable floats, one per group
    codes: tuple  # signed ints in [-qmax, qmax]; 0 at outlier positions
    outlier_indices: tuple  # strictly increasing
    outlier_values: tuple  # fp32 floats, aligned with outlier_indices
    exact_mse: float | None  # None after decode (original unknown)
    exact_l2_error: float | None
    exact_max_abs_error: float | None
    stored_bytes: int


@dataclass(frozen=True)
class MatvecResult:
    values: tuple
    error_bounds: tuple | None  # per-row Cauchy-Schwarz bound, or None
    dense_materialized: int = 0


def _validate_params(bits, group_size, outlier_count, dim):
    if not _is_int(bits) or bits not in _VALID_BITS:
        raise DynamicActivationQuantError(f"bits must be one of {_VALID_BITS}")
    if not _is_int(group_size) or not 1 <= group_size <= MAX_DIM:
        raise DynamicActivationQuantError("group_size out of range")
    if not _is_int(outlier_count) or not 0 <= outlier_count < dim:
        raise DynamicActivationQuantError("outlier_count must satisfy 0 <= k < dim")


def quantize_activation(x, *, enabled=False, bits=8, group_size=64,
                        outlier_count=0, max_l2_error=None):
    """Quantize one token activation vector; exact certificate attached."""
    _require_enabled(enabled)
    if not isinstance(x, (list, tuple)) or not 1 <= len(x) <= MAX_DIM:
        raise DynamicActivationQuantError("x must be a list/tuple of length 1..65536")
    vals = []
    for v in x:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise DynamicActivationQuantError("x entries must be finite numbers")
        vals.append(float(v))
    dim = len(vals)
    _validate_params(bits, group_size, outlier_count, dim)
    if max_l2_error is not None and (
        isinstance(max_l2_error, bool)
        or not isinstance(max_l2_error, (int, float))
        or not math.isfinite(max_l2_error)
        or max_l2_error < 0
    ):
        raise DynamicActivationQuantError("max_l2_error must be a finite number >= 0")

    qmax = (1 << (bits - 1)) - 1
    order = sorted(range(dim), key=lambda i: (-abs(vals[i]), i))
    outlier_set = frozenset(order[:outlier_count])
    outlier_indices = tuple(sorted(outlier_set))
    outlier_values = tuple(_f32(vals[i]) for i in outlier_indices)

    ngroups = (dim + group_size - 1) // group_size
    scales = []
    codes = [0] * dim
    for g in range(ngroups):
        lo, hi = g * group_size, min(dim, (g + 1) * group_size)
        bulk = [i for i in range(lo, hi) if i not in outlier_set]
        bulk_max = max((abs(vals[i]) for i in bulk), default=0.0)
        if bulk_max == 0.0:
            scales.append(0.0)
            continue
        best = None  # (group_mse_sum, scale, group_codes)
        for ratio in _CLIP_RATIOS:
            scale = _f16(ratio * bulk_max / qmax)
            if scale == 0.0:
                continue
            err = 0.0
            group_codes = []
            for i in bulk:
                c = round(vals[i] / scale)
                c = max(-qmax, min(qmax, c))
                group_codes.append(c)
                d = c * scale - vals[i]
                err += d * d
            if best is None or err < best[0]:
                best = (err, scale, group_codes)
        if best is None:
            raise DynamicActivationQuantError("bulk magnitude underflows fp16 scale")
        scales.append(best[1])
        for i, c in zip(bulk, best[2]):
            codes[i] = c

    deq = _dequant_values(dim, group_size, scales, codes,
                          outlier_indices, outlier_values)
    sq = [(deq[i] - vals[i]) ** 2 for i in range(dim)]
    exact_mse = sum(sq) / dim
    exact_l2 = math.sqrt(sum(sq))
    exact_max = max(abs(deq[i] - vals[i]) for i in range(dim))
    if max_l2_error is not None and exact_l2 > max_l2_error:
        raise DynamicActivationQuantError(
            f"certificate exceeded: exact L2 error {exact_l2:.6g} "
            f"> max_l2_error {max_l2_error:.6g}; keep exact activation")
    q = QuantizedActivation(
        dim=dim, bits=bits, group_size=group_size, scales=tuple(scales),
        codes=tuple(codes), outlier_indices=outlier_indices,
        outlier_values=outlier_values, exact_mse=exact_mse,
        exact_l2_error=exact_l2, exact_max_abs_error=exact_max,
        stored_bytes=0)
    return QuantizedActivation(**{**q.__dict__,
                                  "stored_bytes": len(_encode_unchecked(q))})


def _dequant_values(dim, group_size, scales, codes, outlier_indices,
                    outlier_values):
    out = [codes[i] * scales[i // group_size] for i in range(dim)]
    for idx, v in zip(outlier_indices, outlier_values):
        out[idx] = v
    return out


def _check_q(q):
    if not isinstance(q, QuantizedActivation):
        raise DynamicActivationQuantError("expected QuantizedActivation")


def dequantize(q, *, enabled=False):
    _require_enabled(enabled)
    _check_q(q)
    return _dequant_values(q.dim, q.group_size, q.scales, q.codes,
                           q.outlier_indices, q.outlier_values)


def matvec(weights, q, *, enabled=False, max_output_error_bound=None):
    """y = W @ dequantized(x), streamed by group; certified bound per row."""
    _require_enabled(enabled)
    _check_q(q)
    if max_output_error_bound is not None:
        if (isinstance(max_output_error_bound, bool)
                or not isinstance(max_output_error_bound, (int, float))
                or not math.isfinite(max_output_error_bound)
                or max_output_error_bound < 0):
            raise DynamicActivationQuantError(
                "max_output_error_bound must be a finite number >= 0")
        if q.exact_l2_error is None:
            raise DynamicActivationQuantError(
                "cannot certify output bound: certificate unknown after decode")
    if not isinstance(weights, (list, tuple)):
        raise DynamicActivationQuantError("weights must be a list/tuple of rows")
    outlier_map = dict(zip(q.outlier_indices, q.outlier_values))
    values, bounds = [], []
    for row in weights:
        if not isinstance(row, (list, tuple)) or len(row) != q.dim:
            raise DynamicActivationQuantError("each weight row must have length dim")
        total = 0.0
        row_sq = 0.0
        for i, w in enumerate(row):
            if isinstance(w, bool) or not isinstance(w, (int, float)) \
                    or not math.isfinite(w):
                raise DynamicActivationQuantError("weights must be finite numbers")
            row_sq += w * w
            if i in outlier_map:
                total += w * outlier_map[i]
            elif q.codes[i]:
                total += w * q.codes[i] * q.scales[i // q.group_size]
        values.append(total)
        if q.exact_l2_error is not None:
            bounds.append(math.sqrt(row_sq) * q.exact_l2_error)
    if max_output_error_bound is not None and bounds \
            and max(bounds) > max_output_error_bound:
        raise DynamicActivationQuantError(
            f"output certificate exceeded: bound {max(bounds):.6g} "
            f"> {max_output_error_bound:.6g}")
    return MatvecResult(values=tuple(values),
                        error_bounds=tuple(bounds) if bounds else None)


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_unchecked(q):
    qmax = (1 << (q.bits - 1)) - 1
    out = bytearray(MAGIC)
    out += _varint(q.dim)
    out.append(q.bits)
    out += _varint(q.group_size)
    out += _varint(len(q.outlier_indices))
    for s in q.scales:
        out += struct.pack("<e", s)
    acc, acc_bits = 0, 0
    for c in q.codes:
        acc |= (c + qmax) << acc_bits
        acc_bits += q.bits
        while acc_bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
    if acc_bits:
        out.append(acc & 0xFF)
    prev = -1
    for idx in q.outlier_indices:
        out += _varint(idx - prev)
        prev = idx
    for v in q.outlier_values:
        out += struct.pack("<f", v)
    return bytes(out)


def encode(q, *, enabled=False):
    _require_enabled(enabled)
    _check_q(q)
    return _encode_unchecked(q)


def decode(blob, *, enabled=False):
    _require_enabled(enabled)
    if not isinstance(blob, (bytes, bytearray)):
        raise DynamicActivationQuantError("blob must be bytes")
    blob = bytes(blob)
    if not blob.startswith(MAGIC):
        raise DynamicActivationQuantError("bad magic")
    pos = len(MAGIC)

    def read_varint():
        nonlocal pos
        result, shift, start = 0, 0, pos
        while True:
            if pos >= len(blob):
                raise DynamicActivationQuantError("truncated varint")
            b = blob[pos]
            pos += 1
            result |= (b & 0x7F) << shift
            shift += 7
            if shift > 63:
                raise DynamicActivationQuantError("varint too long")
            if not b & 0x80:
                break
        if _varint(result) != blob[start:pos]:
            raise DynamicActivationQuantError("non-minimal varint")
        return result

    dim = read_varint()
    if not 1 <= dim <= MAX_DIM:
        raise DynamicActivationQuantError("dim out of range")
    if pos >= len(blob):
        raise DynamicActivationQuantError("truncated header")
    bits = blob[pos]
    pos += 1
    group_size = read_varint()
    outlier_count = read_varint()
    _validate_params(bits, group_size, outlier_count, dim)
    qmax = (1 << (bits - 1)) - 1
    ngroups = (dim + group_size - 1) // group_size

    def take(n):
        nonlocal pos
        if pos + n > len(blob):
            raise DynamicActivationQuantError("truncated blob")
        chunk = blob[pos:pos + n]
        pos += n
        return chunk

    scales = []
    for _ in range(ngroups):
        s = struct.unpack("<e", take(2))[0]
        if not math.isfinite(s) or s < 0:
            raise DynamicActivationQuantError("invalid scale")
        scales.append(s)
    packed_len = (dim * bits + 7) // 8
    packed = take(packed_len)
    codes = []
    acc, acc_bits, byte_pos = 0, 0, 0
    mask = (1 << bits) - 1
    for _ in range(dim):
        while acc_bits < bits:
            acc |= packed[byte_pos] << acc_bits
            byte_pos += 1
            acc_bits += 8
        raw = acc & mask
        acc >>= bits
        acc_bits -= bits
        if raw == mask:
            raise DynamicActivationQuantError("invalid packed code")
        codes.append(raw - qmax)
    if acc != 0:
        raise DynamicActivationQuantError("nonzero padding bits")
    outlier_indices = []
    prev = -1
    for _ in range(outlier_count):
        delta = read_varint()
        if delta < 1:
            raise DynamicActivationQuantError("outlier indices not increasing")
        prev += delta
        if prev >= dim:
            raise DynamicActivationQuantError("outlier index out of range")
        outlier_indices.append(prev)
    outlier_values = []
    for _ in range(outlier_count):
        v = struct.unpack("<f", take(4))[0]
        if not math.isfinite(v):
            raise DynamicActivationQuantError("invalid outlier value")
        outlier_values.append(v)
    if pos != len(blob):
        raise DynamicActivationQuantError("trailing bytes")
    outlier_set = frozenset(outlier_indices)
    for i in outlier_indices:
        if codes[i] != 0:
            raise DynamicActivationQuantError("nonzero code at outlier position")
    for g in range(ngroups):
        lo, hi = g * group_size, min(dim, (g + 1) * group_size)
        group_codes = [codes[i] for i in range(lo, hi) if i not in outlier_set]
        if scales[g] == 0.0 and any(group_codes):
            raise DynamicActivationQuantError("zero scale with nonzero code")
        if scales[g] > 0.0 and not any(group_codes):
            raise DynamicActivationQuantError("positive scale over all-zero group")
    return QuantizedActivation(
        dim=dim, bits=bits, group_size=group_size, scales=tuple(scales),
        codes=tuple(codes), outlier_indices=tuple(outlier_indices),
        outlier_values=tuple(outlier_values), exact_mse=None,
        exact_l2_error=None, exact_max_abs_error=None,
        stored_bytes=len(blob))
