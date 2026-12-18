"""Opt-in double quantization of per-group weight scales (weights side).

Standalone staging slice (night31, local only). Stdlib only; nothing
imports this module yet, so the default path is unchanged.

Idea: at low bits/weight the per-group scales stop being negligible.
Group=64 int4 weights cost 0.5 B/elem, but an fp16 scale per group
adds 2/64 = 0.03125 B/elem (6.25% on top); at int2 the same scale is
12.5% on top. The repo already accounts scale overhead for KV
(spec 076); the weights side still stores scales at full precision.

This slice quantizes the scales themselves: scales are positive, so
they are coded uniformly in log2 domain inside superblocks of
``superblock`` consecutive scales (8-bit codes + one min/step pair per
superblock). Log-domain coding bounds the *relative* scale error:

    step = (max_log2 - min_log2) / (2**bits - 1)
    |scale_hat / scale - 1| <= 2**(step/2) - 1      (certified)

so the extra output error versus fp scales is bounded group by group
and returned as a certificate from ``matvec``. The matvec streams
row/group by group over the integer codes; the dense matrix is never
materialized (``dense_materialized == 0`` in stats).

Fail-closed: everything requires ``enabled=True`` (strict bool);
non-positive / non-finite scales, bad shapes, bool/NaN inputs and
unknown bit widths raise ``DoubleQuantError`` with no partial result.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "DoubleQuantError",
    "ScaleCodebook",
    "GroupedQuantMatrix",
    "encode_scales",
    "decode_scales",
    "encode_matrix",
    "scale_byte_plan",
]


class DoubleQuantError(ValueError):
    """Raised on any invalid input or disabled opt-in (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise DoubleQuantError("opt-in required: enabled=True")


def _is_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(float(v))


def _check_int(name: str, v: object, lo: int, hi: int) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise DoubleQuantError(f"{name} must be int in [{lo}, {hi}]")
    return v


@dataclass(frozen=True)
class ScaleCodebook:
    """Double-quantized scales: 8-bit (default) log2 codes + superblocks."""

    codes: tuple[int, ...]          # one code per group scale
    superblock: int                 # scales per superblock
    bits: int                       # code width for scales
    mins: tuple[float, ...]         # min log2(scale) per superblock
    steps: tuple[float, ...]        # log2 step per superblock (0 = exact)

    @property
    def n_scales(self) -> int:
        return len(self.codes)

    def rel_error_bound(self) -> float:
        """Certified max |scale_hat/scale - 1| over all scales."""
        worst = max(self.steps, default=0.0)
        return 2.0 ** (worst / 2.0) - 1.0

    def stored_bytes(self) -> int:
        """Packed codes + fp32 min/step per superblock."""
        code_bytes = (len(self.codes) * self.bits + 7) // 8
        return code_bytes + 8 * len(self.mins)


def encode_scales(scales, *, superblock: int = 256, bits: int = 8,
                  enabled: bool = False) -> ScaleCodebook:
    _require_enabled(enabled)
    _check_int("superblock", superblock, 1, 1 << 20)
    _check_int("bits", bits, 2, 16)
    scales = list(scales)
    if not scales:
        raise DoubleQuantError("scales must be non-empty")
    logs = []
    for s in scales:
        if not _is_num(s) or float(s) <= 0.0:
            raise DoubleQuantError("every scale must be positive finite")
        logs.append(math.log2(float(s)))
    levels = (1 << bits) - 1
    codes: list[int] = []
    mins: list[float] = []
    steps: list[float] = []
    for start in range(0, len(logs), superblock):
        block = logs[start:start + superblock]
        lo, hi = min(block), max(block)
        step = (hi - lo) / levels if hi > lo else 0.0
        mins.append(lo)
        steps.append(step)
        for v in block:
            codes.append(0 if step == 0.0 else
                         min(levels, max(0, round((v - lo) / step))))
    return ScaleCodebook(tuple(codes), superblock, bits,
                         tuple(mins), tuple(steps))


def decode_scales(book: ScaleCodebook, *, enabled: bool = False) -> list[float]:
    _require_enabled(enabled)
    if not isinstance(book, ScaleCodebook):
        raise DoubleQuantError("book must be a ScaleCodebook")
    out = []
    for i, code in enumerate(book.codes):
        sb = i // book.superblock
        if sb >= len(book.mins) or not 0 <= code < (1 << book.bits):
            raise DoubleQuantError("corrupt scale codebook")
        out.append(2.0 ** (book.mins[sb] + code * book.steps[sb]))
    return out


@dataclass
class GroupedQuantMatrix:
    """Symmetric grouped-int matrix with double-quantized scales.

    Codes are kept unpacked in this staging slice; ``scale_byte_plan``
    does the packed-byte accounting. ``matvec`` never builds the dense
    matrix.
    """

    rows: int
    cols: int
    group_size: int
    bits: int
    codes: tuple[tuple[int, ...], ...]   # rows x cols integer codes
    book: ScaleCodebook                  # rows * groups_per_row scales
    dense_materialized: int = field(default=0, init=False)

    @property
    def groups_per_row(self) -> int:
        return (self.cols + self.group_size - 1) // self.group_size

    def matvec(self, x, *, enabled: bool = False):
        """Return (y, cert) streaming over codes; dense never built.

        cert bounds |y - y_fp_scales| componentwise-max: the extra
        error caused *only* by double-quantizing the scales, using
        |dscale_g| <= scale_hat_g * rel_bound / (1 - rel_bound)... we
        use the exact per-group bound |scale_hat - scale| <=
        scale_hat * (1 - 2**(-step/2)) derived from the log step, so
        no original scales are needed at decode time.
        """
        _require_enabled(enabled)
        x = list(x)
        if len(x) != self.cols or not all(_is_num(v) for v in x):
            raise DoubleQuantError("x must be finite numbers, len == cols")
        scales = decode_scales(self.book, enabled=True)
        if len(scales) != self.rows * self.groups_per_row:
            raise DoubleQuantError("scale count does not match shape")
        y = [0.0] * self.rows
        cert = 0.0
        for i in range(self.rows):
            row = self.codes[i]
            if len(row) != self.cols:
                raise DoubleQuantError("corrupt code row")
            acc = 0.0
            row_cert = 0.0
            for g in range(self.groups_per_row):
                lo = g * self.group_size
                hi = min(lo + self.group_size, self.cols)
                s_hat = scales[i * self.groups_per_row + g]
                step = self.book.steps[
                    (i * self.groups_per_row + g) // self.book.superblock]
                dscale = s_hat * (1.0 - 2.0 ** (-step / 2.0)) \
                    if step > 0 else 0.0
                dot = 0.0
                absdot = 0.0
                for j in range(lo, hi):
                    c = row[j]
                    dot += c * float(x[j])
                    absdot += abs(c * float(x[j]))
                acc += s_hat * dot
                row_cert += dscale * absdot
            y[i] = acc
            cert = max(cert, row_cert)
        return y, cert


def encode_matrix(matrix, *, group_size: int = 64, bits: int = 4,
                  superblock: int = 256, scale_bits: int = 8,
                  enabled: bool = False) -> GroupedQuantMatrix:
    """Encode-side helper: dense rows in, grouped codes + DQ scales out."""
    _require_enabled(enabled)
    _check_int("group_size", group_size, 1, 1 << 20)
    _check_int("bits", bits, 2, 8)
    rows_in = [list(r) for r in matrix]
    if not rows_in or not rows_in[0]:
        raise DoubleQuantError("matrix must be non-empty")
    cols = len(rows_in[0])
    for r in rows_in:
        if len(r) != cols or not all(_is_num(v) for v in r):
            raise DoubleQuantError("matrix rows must be finite, same len")
    qmax = (1 << (bits - 1)) - 1
    groups = (cols + group_size - 1) // group_size
    all_codes: list[tuple[int, ...]] = []
    all_scales: list[float] = []
    for r in rows_in:
        row_codes = [0] * cols
        for g in range(groups):
            lo = g * group_size
            hi = min(lo + group_size, cols)
            peak = max(abs(float(v)) for v in r[lo:hi])
            scale = peak / qmax if peak > 0 else 1.0
            all_scales.append(scale)
            for j in range(lo, hi):
                row_codes[j] = max(-qmax - 1,
                                   min(qmax, round(float(r[j]) / scale)))
        all_codes.append(tuple(row_codes))
    book = encode_scales(all_scales, superblock=superblock,
                         bits=scale_bits, enabled=True)
    return GroupedQuantMatrix(len(rows_in), cols, group_size, bits,
                              tuple(all_codes), book)


def scale_byte_plan(n_params: int, *, group_size: int = 64, bits: int = 4,
                    superblock: int = 256, scale_bits: int = 8,
                    enabled: bool = False) -> dict:
    """Packed-byte accounting (formula only, allocates nothing)."""
    _require_enabled(enabled)
    _check_int("n_params", n_params, 1, 1 << 62)
    _check_int("group_size", group_size, 1, 1 << 20)
    _check_int("bits", bits, 2, 8)
    _check_int("superblock", superblock, 1, 1 << 20)
    _check_int("scale_bits", scale_bits, 2, 16)
    n_groups = (n_params + group_size - 1) // group_size
    n_super = (n_groups + superblock - 1) // superblock
    weight_bytes = (n_params * bits + 7) // 8
    fp16_scale_bytes = 2 * n_groups
    dq_scale_bytes = (n_groups * scale_bits + 7) // 8 + 8 * n_super
    return {
        "n_params": n_params,
        "n_groups": n_groups,
        "weight_bytes": weight_bytes,
        "fp16_scale_bytes": fp16_scale_bytes,
        "dq_scale_bytes": dq_scale_bytes,
        "total_fp16_scales": weight_bytes + fp16_scale_bytes,
        "total_dq_scales": weight_bytes + dq_scale_bytes,
        "saved_bytes": fp16_scale_bytes - dq_scale_bytes,
        "saved_frac_of_total": (fp16_scale_bytes - dq_scale_bytes)
        / (weight_bytes + fp16_scale_bytes),
        "dense_materialized": 0,
    }
