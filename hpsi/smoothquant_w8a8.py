"""SmoothQuant-style W8A8 activation+weight quantization, opt-in.

Gap this fills: every queued quantization slice is weight-only --
RTN/GPTQ (night43), AWQ channel scaling (night37), SpQR outliers
(night35), LoftQ (night38), double-quant (night31), LUT matvec
(night42). Activations stay float, so the matvec still needs float
multiply-accumulate and float activation traffic. Quantizing
activations too (W8A8: int8 weights x int8 activations, integer
accumulation) is blocked in real transformers by a few outlier
activation channels whose magnitude dwarfs the rest: a per-token
int8 scale set by the outlier crushes every other channel to a
handful of codes.

Method (SmoothQuant family, stdlib reference): migrate the
quantization difficulty from activations to weights with a
per-input-channel smoothing factor computed from calibration
activation absmax ``a_j`` and weight column absmax ``w_j``:

    s_j = a_j**alpha / w_j**(1 - alpha)     (alpha in [0, 1])
    W'_ij = W_ij * s_j        x'_j = x_j / s_j
    W' x' = W x               (exact before quantization)

``s`` is normalised to geometric mean 1 (a global factor is absorbed
by the quantizer scales anyway) and clamped to a configured ratio,
with clamps counted. Weights are then quantized per row (symmetric
signed codes, static scale), activations per token (symmetric,
dynamic scale), and the matvec is integer accumulation:
``out_i = row_scale_i * act_scale * sum_j codeW_ij * codeX_j``.
No dense dequantized matrix is materialized
(``dense_materialized = 0``). ``encode_plain`` produces the
unsmoothed W8A8 baseline (``s = 1``, no smoothing vector stored)
for honest A/B; the smoothed entry honestly pays ``cols`` extra
float32 values for ``s``.

Honest limits, by construction: smoothing only helps when outlier
channels exist and stay put. With uniform channels there is nothing
to migrate and the extra weight-range distortion can make output
error *worse* than plain W8A8; if the outlier channels move between
calibration and deployment, the smoothing actively hurts (both are
benchmark negatives). ``alpha`` trades activation error against
weight error -- extremes lose. This is a Python reference: integer
accumulation here is not faster than float, and no latency, quality
or perplexity claim is made. Per-token dynamic activation scales
already absorb per-token magnitude; smoothing addresses only
per-channel imbalance.

Fail-closed, stdlib only, nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class SmoothQuantError(ValueError):
    """Raised on any invalid input or corrupted entry (fail-closed)."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_matrix(matrix, name="matrix"):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise SmoothQuantError(f"{name} must be a non-empty list of rows")
    cols = None
    out = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise SmoothQuantError(f"{name} rows must be non-empty lists")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise SmoothQuantError(f"{name} is ragged")
        clean = []
        for v in row:
            if not _is_number(v) or not math.isfinite(v):
                raise SmoothQuantError(f"{name} has non-finite/non-numeric value")
            clean.append(float(v))
        out.append(clean)
    return out


def _validate_vector(vec, length, name):
    if not isinstance(vec, (list, tuple)) or len(vec) != length:
        raise SmoothQuantError(f"{name} must have length {length}")
    out = []
    for v in vec:
        if not _is_number(v) or not math.isfinite(v):
            raise SmoothQuantError(f"{name} has non-finite/non-numeric value")
        out.append(float(v))
    return out


@dataclass(frozen=True)
class SmoothQuantEntry:
    rows: int
    cols: int
    weight_bits: int
    act_bits: int
    alpha: float
    smoothed: bool
    codes: tuple          # tuple[tuple[int, ...], ...] symmetric signed
    row_scales: tuple     # per-row float scale
    smoothing: tuple      # per-column s_j (all 1.0 when not smoothed)
    dead_channels: int    # a_j == 0 or w_j == 0 -> s_j forced to 1
    clamped_channels: int
    dense_materialized: int = 0

    @property
    def stored_bytes(self) -> int:
        packed = (self.rows * self.cols * self.weight_bits + 7) // 8
        scales = self.rows * 4  # float32 row scales
        smoothing = self.cols * 4 if self.smoothed else 0
        return packed + scales + smoothing

    @property
    def bits_per_weight(self) -> float:
        return self.stored_bytes * 8.0 / (self.rows * self.cols)


def smooth_weights(weights, smoothing):
    """Return W' with W'_ij = W_ij * s_j (exactness helper)."""
    w = _validate_matrix(weights, "weights")
    s = _validate_vector(smoothing, len(w[0]), "smoothing")
    if any(v <= 0 for v in s):
        raise SmoothQuantError("smoothing factors must be > 0")
    return [[v * s[j] for j, v in enumerate(row)] for row in w]


def smooth_activation(x, smoothing):
    """Return x' with x'_j = x_j / s_j (exactness helper)."""
    if not isinstance(smoothing, (list, tuple)) or not smoothing:
        raise SmoothQuantError("smoothing must be a non-empty list")
    s = _validate_vector(smoothing, len(smoothing), "smoothing")
    if any(v <= 0 for v in s):
        raise SmoothQuantError("smoothing factors must be > 0")
    xv = _validate_vector(x, len(s), "activation")
    return [v / s[j] for j, v in enumerate(xv)]


class SmoothQuantW8A8:
    """Opt-in encoder/matvec. ``enabled=True`` (exactly) is required."""

    def __init__(self, *, enabled=False, alpha=0.5, weight_bits=8,
                 act_bits=8, max_smoothing_ratio=1e4):
        if enabled is not True:
            raise SmoothQuantError("opt-in required: enabled=True exactly")
        if not _is_number(alpha) or not (0.0 <= alpha <= 1.0):
            raise SmoothQuantError("alpha must be in [0, 1]")
        for name, bits in (("weight_bits", weight_bits),
                           ("act_bits", act_bits)):
            if not isinstance(bits, int) or isinstance(bits, bool) \
                    or not (2 <= bits <= 8):
                raise SmoothQuantError(f"{name} must be an int in [2, 8]")
        if not _is_number(max_smoothing_ratio) \
                or not math.isfinite(max_smoothing_ratio) \
                or max_smoothing_ratio < 1.0:
            raise SmoothQuantError("max_smoothing_ratio must be finite, >= 1")
        self.alpha = float(alpha)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.max_smoothing_ratio = float(max_smoothing_ratio)

    # -- encode -----------------------------------------------------

    def _smoothing_factors(self, w, act_absmax):
        cols = len(w[0])
        raw, dead_flags = [], []
        for j in range(cols):
            w_max = max(abs(row[j]) for row in w)
            dead = act_absmax[j] == 0.0 or w_max == 0.0
            dead_flags.append(dead)
            raw.append(1.0 if dead else
                       act_absmax[j] ** self.alpha
                       / w_max ** (1.0 - self.alpha))
        # Normalise geometric mean of live factors to 1 (a global
        # factor is absorbed by the quantizer scales anyway); dead
        # channels stay exactly 1.
        live = [raw[j] for j in range(cols) if not dead_flags[j]]
        geo = math.exp(sum(math.log(v) for v in live) / len(live)) \
            if live else 1.0
        cap = self.max_smoothing_ratio
        s, clamped = [], 0
        for j in range(cols):
            v = 1.0 if dead_flags[j] else raw[j] / geo
            if v > cap:
                v, clamped = cap, clamped + 1
            elif v < 1.0 / cap:
                v, clamped = 1.0 / cap, clamped + 1
            s.append(v)
        return s, sum(dead_flags), clamped

    def _quantize_weights(self, w, s, smoothed, dead, clamped):
        qmax = (1 << (self.weight_bits - 1)) - 1
        codes, row_scales = [], []
        for row in w:
            scaled = [row[j] * s[j] for j in range(len(row))]
            peak = max(abs(v) for v in scaled)
            scale = peak / qmax if peak > 0 else 1.0
            row_scales.append(scale)
            codes.append(tuple(
                max(-qmax, min(qmax, round(v / scale))) for v in scaled))
        return SmoothQuantEntry(
            rows=len(w), cols=len(w[0]),
            weight_bits=self.weight_bits, act_bits=self.act_bits,
            alpha=self.alpha if smoothed else 0.0,
            smoothed=smoothed, codes=tuple(codes),
            row_scales=tuple(row_scales), smoothing=tuple(s),
            dead_channels=dead, clamped_channels=clamped)

    def encode(self, weights, *, calibration_activations=None,
               act_absmax=None):
        """Smoothed encode. Exactly one calibration source required."""
        if (calibration_activations is None) == (act_absmax is None):
            raise SmoothQuantError(
                "exactly one of calibration_activations / act_absmax")
        w = _validate_matrix(weights, "weights")
        cols = len(w[0])
        if act_absmax is not None:
            a = _validate_vector(act_absmax, cols, "act_absmax")
            if any(v < 0 for v in a):
                raise SmoothQuantError("act_absmax must be >= 0")
        else:
            acts = _validate_matrix(calibration_activations,
                                     "calibration_activations")
            if len(acts[0]) != cols:
                raise SmoothQuantError(
                    "calibration width != weight columns")
            a = [max(abs(row[j]) for row in acts) for j in range(cols)]
        s, dead, clamped = self._smoothing_factors(w, a)
        return self._quantize_weights(w, s, True, dead, clamped)

    def encode_plain(self, weights):
        """Unsmoothed W8A8 baseline (s = 1, no smoothing stored)."""
        w = _validate_matrix(weights, "weights")
        return self._quantize_weights(w, [1.0] * len(w[0]),
                                      False, 0, 0)

    # -- runtime ----------------------------------------------------

    def _validate_entry(self, entry):
        if not isinstance(entry, SmoothQuantEntry):
            raise SmoothQuantError("entry must be a SmoothQuantEntry")
        if entry.rows <= 0 or entry.cols <= 0:
            raise SmoothQuantError("entry shape invalid")
        if len(entry.codes) != entry.rows \
                or any(len(r) != entry.cols for r in entry.codes):
            raise SmoothQuantError("entry codes shape mismatch")
        if len(entry.row_scales) != entry.rows \
                or len(entry.smoothing) != entry.cols:
            raise SmoothQuantError("entry scales/smoothing shape mismatch")
        qmax = (1 << (entry.weight_bits - 1)) - 1
        for row in entry.codes:
            for c in row:
                if not isinstance(c, int) or isinstance(c, bool) \
                        or not (-qmax <= c <= qmax):
                    raise SmoothQuantError("entry code out of range")
        for v in entry.row_scales:
            if not _is_number(v) or not math.isfinite(v) or v <= 0:
                raise SmoothQuantError("entry row scale invalid")
        for v in entry.smoothing:
            if not _is_number(v) or not math.isfinite(v) or v <= 0:
                raise SmoothQuantError("entry smoothing invalid")
        if entry.act_bits != self.act_bits \
                or entry.weight_bits != self.weight_bits:
            raise SmoothQuantError("entry bits != configured bits")

    def matvec(self, entry, x):
        """Integer-accumulation matvec; dense_materialized stays 0."""
        self._validate_entry(entry)
        xv = _validate_vector(x, entry.cols, "activation")
        xs = [xv[j] / entry.smoothing[j] for j in range(entry.cols)]
        peak = max(abs(v) for v in xs)
        if peak == 0.0:
            return [0.0] * entry.rows
        qmax_a = (1 << (self.act_bits - 1)) - 1
        act_scale = peak / qmax_a
        x_codes = [max(-qmax_a, min(qmax_a, round(v / act_scale)))
                   for v in xs]
        out = []
        for i in range(entry.rows):
            acc = 0  # integer accumulation, no dense dequantization
            row = entry.codes[i]
            for j in range(entry.cols):
                acc += row[j] * x_codes[j]
            out.append(acc * entry.row_scales[i] * act_scale)
        return out
