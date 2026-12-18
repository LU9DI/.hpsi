"""OCP microscaling (MX) block floating point, opt-in, stdlib reference.

Gap this fills: every queued/merged compression slice stores weights as
affine integer codes with a float scale -- RTN/GPTQ (night43), AWQ
(night37), SmoothQuant W8A8 (night44), SpQR (night35), LoftQ (night38),
double-quant scales (night31), LUT codebook (night42), Wanda N:M int
codes (night45). None implements the OCP Microscaling format family
(MXFP4/MXFP6/MXFP8): elements are tiny floats (E2M1, E3M2/E2M3,
E4M3/E5M2) sharing one power-of-two exponent (E8M0, 1 byte) per block
of 32 elements. That is the format current accelerators consume
natively, and its error profile differs from int codes: element levels
are non-uniform (denser near zero, like NF4) and the shared scale is
constrained to a power of two.

Method: per row, per block of ``block`` (default 32) consecutive
weights, pick the smallest E8M0 exponent such that max|w| fits the
element format's max finite level, encode each element
round-to-nearest-even into the element format, store packed codes +
1 exponent byte per block. MXFP4 = 4.25 bits/weight at block 32
(4 + 8/32), MXFP6 = 6.25, MXFP8 = 8.25. ``matvec`` decodes block by
block on the fly; no dense dequantized matrix is materialized
(``dense_materialized = 0``).

Baseline in-module for honest A/B: ``encode_int_group`` -- symmetric
int codes of the same bit width, same block size, one fp16 scale per
block (0.25 bpw *more* than MX at block 32, stated wherever compared).

Honest limits, by construction: the power-of-two shared exponent
wastes up to 2x of element range (a block whose max sits just above a
power-of-two boundary quantizes everything else one binade coarser
than an fp16-scale int block would). One outlier in a block crushes
the other 31 elements toward zero -- MX has no outlier channel (that
is SpQR's job, night35, not combined here). E2M1 has only 8 magnitude
levels; on uniform-magnitude weights int4's 8 uniform levels can win
(benchmark negative). This Python reference is not faster than dense
and makes no latency, quality or perplexity claim; hardware MX speed
needs native kernels. No weights are downloaded; synthetic only.

Fail-closed, stdlib only, nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["MXError", "MXEncoder", "MXEntry", "IntGroupEntry",
           "ELEMENT_FORMATS"]


class MXError(ValueError):
    """Raised on any invalid input or corrupted entry (fail-closed)."""


# name -> (total bits, exponent bits, mantissa bits, bias, has_nan_code)
# OCP MX spec element formats. E4M3 (OCP variant): no infinity, NaN is
# S.1111.111 only, max finite 448. E5M2: IEEE-like, inf + NaN.
# E3M2/E2M3/E2M1: no inf/NaN encodings.
ELEMENT_FORMATS = {
    "e2m1": (4, 2, 1, 1, False),
    "e2m3": (6, 2, 3, 1, False),
    "e3m2": (6, 3, 2, 3, False),
    "e4m3": (8, 4, 3, 7, True),
    "e5m2": (8, 5, 2, 15, True),
}

_E8M0_BIAS = 127
_E8M0_NAN = 0xFF


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _element_levels(fmt: str):
    """Sorted [(code, value)] for all finite codes of the format."""
    bits, ebits, mbits, bias, _ = ELEMENT_FORMATS[fmt]
    out = []
    for code in range(1 << bits):
        sign = -1.0 if code >> (bits - 1) else 1.0
        exp = (code >> mbits) & ((1 << ebits) - 1)
        man = code & ((1 << mbits) - 1)
        if fmt == "e4m3" and exp == (1 << ebits) - 1 and man == (1 << mbits) - 1:
            continue  # NaN encoding, never produced/accepted
        if fmt == "e5m2" and exp == (1 << ebits) - 1:
            continue  # inf/NaN, never produced/accepted
        if exp == 0:
            val = sign * (man / (1 << mbits)) * 2.0 ** (1 - bias)
        else:
            val = sign * (1.0 + man / (1 << mbits)) * 2.0 ** (exp - bias)
        out.append((code, val))
    return out


def _validate_matrix(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise MXError("matrix must be a non-empty list of rows")
    cols = None
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise MXError("each row must be a non-empty list")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise MXError("ragged matrix")
        for v in row:
            if not _is_number(v):
                raise MXError("weights must be finite numbers, not bool")
    return len(matrix), cols


@dataclass(frozen=True)
class MXEntry:
    fmt: str
    block: int
    rows: int
    cols: int
    exponents: tuple  # E8M0 bytes, row-major per block
    codes: tuple      # element codes, row-major
    downloaded_bytes: int = 0
    dense_materialized: int = 0

    @property
    def bits_per_weight(self) -> float:
        bits = ELEMENT_FORMATS[self.fmt][0]
        return bits + 8.0 / self.block

    @property
    def stored_bytes(self) -> int:
        bits = ELEMENT_FORMATS[self.fmt][0]
        return (self.rows * self.cols * bits + 7) // 8 \
            + len(self.exponents)


@dataclass(frozen=True)
class IntGroupEntry:
    bits: int
    block: int
    rows: int
    cols: int
    scales: tuple  # fp16-rounded float per block
    codes: tuple   # signed int codes
    downloaded_bytes: int = 0
    dense_materialized: int = 0

    @property
    def bits_per_weight(self) -> float:
        return self.bits + 16.0 / self.block

    @property
    def stored_bytes(self) -> int:
        return (self.rows * self.cols * self.bits + 7) // 8 \
            + 2 * len(self.scales)


class MXEncoder:
    """Opt-in MX encoder. ``enabled`` must be exactly ``True``."""

    def __init__(self, *, enabled=False, fmt="e2m1", block=32):
        if enabled is not True:
            raise MXError("opt-in required: enabled=True exactly")
        if fmt not in ELEMENT_FORMATS:
            raise MXError(f"unknown element format {fmt!r}")
        if isinstance(block, bool) or not isinstance(block, int) \
                or block not in (8, 16, 32, 64):
            raise MXError("block must be one of 8/16/32/64")
        self.fmt = fmt
        self.block = block
        self._levels = _element_levels(fmt)
        self._max_level = max(v for _, v in self._levels)

    # -- encode -----------------------------------------------------
    def encode(self, matrix) -> MXEntry:
        rows, cols = _validate_matrix(matrix)
        if cols % self.block:
            raise MXError("cols must be a multiple of block")
        exponents, codes = [], []
        for row in matrix:
            for start in range(0, cols, self.block):
                chunk = row[start:start + self.block]
                peak = max(abs(v) for v in chunk)
                if peak == 0.0:
                    exponents.append(0)  # 2^-127; all codes zero anyway
                    codes.extend([0] * self.block)
                    continue
                # smallest power-of-two scale with peak/scale <= max_level
                exp = math.ceil(math.log2(peak / self._max_level))
                byte = exp + _E8M0_BIAS
                if byte < 0 or byte >= _E8M0_NAN:
                    raise MXError("block magnitude outside E8M0 range")
                scale = 2.0 ** exp
                exponents.append(byte)
                for v in chunk:
                    codes.append(self._encode_element(v / scale))
        return MXEntry(self.fmt, self.block, rows, cols,
                       tuple(exponents), tuple(codes))

    def _encode_element(self, x: float) -> int:
        # nearest level, ties to even code LSB (round-to-nearest-even)
        best_code, best_dist = None, None
        for code, val in self._levels:
            dist = abs(x - val)
            if best_dist is None or dist < best_dist - 1e-15 or (
                    abs(dist - best_dist) <= 1e-15
                    and code % 2 == 0 and best_code % 2 == 1):
                best_code, best_dist = code, dist
        return best_code

    # -- decode / matvec --------------------------------------------
    def _check_entry(self, entry):
        if not isinstance(entry, MXEntry):
            raise MXError("not an MXEntry")
        if entry.fmt != self.fmt or entry.block != self.block:
            raise MXError("entry fmt/block mismatch with encoder")
        if entry.rows <= 0 or entry.cols <= 0 \
                or entry.cols % self.block:
            raise MXError("entry shape invalid")
        if len(entry.codes) != entry.rows * entry.cols:
            raise MXError("entry code count mismatch")
        if len(entry.exponents) != entry.rows * (entry.cols // self.block):
            raise MXError("entry exponent count mismatch")
        bits = ELEMENT_FORMATS[self.fmt][0]
        valid = {c for c, _ in self._levels}
        for c in entry.codes:
            if isinstance(c, bool) or not isinstance(c, int) \
                    or c not in valid:
                raise MXError("entry contains invalid element code")
        for b in entry.exponents:
            if isinstance(b, bool) or not isinstance(b, int) \
                    or b < 0 or b >= _E8M0_NAN:
                raise MXError("entry contains invalid E8M0 exponent")

    def decode_row(self, entry: MXEntry, r: int):
        self._check_entry(entry)
        if isinstance(r, bool) or not isinstance(r, int) \
                or not 0 <= r < entry.rows:
            raise MXError("row index out of range")
        lut = dict(self._levels)
        out = []
        blocks = entry.cols // self.block
        for b in range(blocks):
            scale = 2.0 ** (entry.exponents[r * blocks + b] - _E8M0_BIAS)
            base = r * entry.cols + b * self.block
            out.extend(lut[entry.codes[base + i]] * scale
                       for i in range(self.block))
        return out

    def matvec(self, entry: MXEntry, x):
        self._check_entry(entry)
        if not isinstance(x, (list, tuple)) or len(x) != entry.cols \
                or any(not _is_number(v) for v in x):
            raise MXError("x must be finite numbers of length cols")
        lut = dict(self._levels)
        blocks = entry.cols // self.block
        out = []
        for r in range(entry.rows):
            acc = 0.0
            for b in range(blocks):
                scale = 2.0 ** (entry.exponents[r * blocks + b]
                                - _E8M0_BIAS)
                base = r * entry.cols + b * self.block
                inner = 0.0
                for i in range(self.block):
                    inner += lut[entry.codes[base + i]] * x[b * self.block + i]
                acc += scale * inner
            out.append(acc)
        return out

    # -- int baseline (same bits/block, fp16 scale: +0.25 bpw) -------
    def encode_int_group(self, matrix, bits=None) -> IntGroupEntry:
        rows, cols = _validate_matrix(matrix)
        if cols % self.block:
            raise MXError("cols must be a multiple of block")
        if bits is None:
            bits = ELEMENT_FORMATS[self.fmt][0]
        if isinstance(bits, bool) or not isinstance(bits, int) \
                or not 2 <= bits <= 8:
            raise MXError("bits must be int in 2..8")
        qmax = (1 << (bits - 1)) - 1
        scales, codes = [], []
        for row in matrix:
            for start in range(0, cols, self.block):
                chunk = row[start:start + self.block]
                peak = max(abs(v) for v in chunk)
                scale = peak / qmax if peak else 1.0
                # round scale to fp16 precision (what storage would hold)
                scale = _to_fp16(scale)
                if scale <= 0 or not math.isfinite(scale):
                    raise MXError("scale outside fp16 range")
                scales.append(scale)
                for v in chunk:
                    q = round(v / scale)
                    codes.append(max(-qmax - 1, min(qmax, q)))
        return IntGroupEntry(bits, self.block, rows, cols,
                             tuple(scales), tuple(codes))

    def matvec_int_group(self, entry: IntGroupEntry, x):
        if not isinstance(entry, IntGroupEntry) \
                or entry.block != self.block \
                or entry.cols % self.block \
                or len(entry.codes) != entry.rows * entry.cols \
                or len(entry.scales) != entry.rows * (entry.cols // self.block) \
                or any(not _is_number(s) or s <= 0 for s in entry.scales):
            raise MXError("invalid int-group entry")
        qmax = (1 << (entry.bits - 1)) - 1
        if any(isinstance(c, bool) or not isinstance(c, int)
               or not -qmax - 1 <= c <= qmax for c in entry.codes):
            raise MXError("int-group code out of range")
        if not isinstance(x, (list, tuple)) or len(x) != entry.cols \
                or any(not _is_number(v) for v in x):
            raise MXError("x must be finite numbers of length cols")
        blocks = entry.cols // self.block
        out = []
        for r in range(entry.rows):
            acc = 0.0
            for b in range(blocks):
                base = r * entry.cols + b * self.block
                inner = sum(entry.codes[base + i] * x[b * self.block + i]
                            for i in range(self.block))
                acc += entry.scales[r * blocks + b] * inner
            out.append(acc)
        return out


def _to_fp16(v: float) -> float:
    import struct
    return struct.unpack("e", struct.pack("e", v))[0]
