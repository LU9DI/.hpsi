"""Activation-aware per-channel weight scaling (AWQ-style), opt-in.

Gap this fills: group-wise low-bit weight quantization (and the queued
double-quantized scales / sparse-outlier slices) treats every input
channel as equally important. In real transformers a small set of input
channels carries much larger activations; quantization error in those
columns is amplified by the activation, while error in quiet columns is
nearly free. Uniform group scales therefore spend resolution where it
does not matter and starve the columns that decide output quality --
exactly the quality loss that blocks going to fewer bits (smaller
memory, the HPSI objective) at equal quality.

Transform (exact before quantization): with per-input-channel scales
``s_j > 0``,

    y = W x = (W diag(s)) (x / s)

so scaling salient columns up (``s_j`` large where the caller's
calibration magnitude ``a_j`` is large) makes those weights larger
relative to their group quantization scale, i.e. finer relative
resolution, while quiet columns shrink. ``s_j = clip((a_j/geomean(a))
** alpha, 1/clip, clip)``; ``alpha`` is grid-searched at encode time
minimising the exact calibration objective
``sum_j a_j^2 * sum_i delta_ij^2`` (expected squared output error if
``Var(x_j) = a_j^2`` and channels are independent -- an assumption,
labelled as such). ``alpha = 0`` (the unscaled baseline) is always in
the default grid, so the chosen objective never exceeds baseline *on
the calibration objective* -- that is by construction, not evidence of
generalisation; held-out / shifted activations can be worse (see the
benchmark's honest negative).

At runtime ``x / s`` can in principle fold into the preceding
RMSNorm gain / previous linear, so the integrated cost can be ~zero;
this standalone slice does NOT do that folding -- ``matvec`` divides by
``s`` explicitly and the byte plan counts ``s`` as fp16 per column.

Fail-closed, stdlib only, nothing imports this module by default.
No dense dequantised matrix is materialised in ``matvec``
(``dense_materialized = 0`` in every entry).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class ActivationScalingError(ValueError):
    """Raised on any invalid input or corrupted entry (fail-closed)."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class ScaledEntry:
    rows: int
    cols: int
    bits: int
    group_size: int
    alpha: float
    codes: tuple  # tuple[tuple[int, ...], ...], symmetric signed codes
    group_scales: tuple  # tuple[tuple[float, ...], ...] per row, per group
    channel_scales: tuple  # s_j, len == cols, all > 0
    weighted_error: float  # sum_j a_j^2 * sum_i delta_ij^2 (calibration)
    baseline_weighted_error: float  # same objective at alpha = 0
    residual_l2: float  # unweighted ||W - W_hat||_F
    max_abs_error: float
    weighted_row_l1: tuple  # per row: sum_j a_j * |delta_ij|
    dense_materialized: int = 0


class ActivationAwareScaler:
    """Opt-in encoder/matvec. ``enabled=True`` (exactly) is required."""

    def __init__(self, *, enabled=False, bits=4, group_size=64,
                 alpha=None, clip=8.0):
        if enabled is not True:
            raise ActivationScalingError(
                "opt-in required: pass enabled=True explicitly")
        if not isinstance(bits, int) or isinstance(bits, bool) \
                or not 2 <= bits <= 8:
            raise ActivationScalingError("bits must be an int in [2, 8]")
        if not isinstance(group_size, int) \
                or isinstance(group_size, bool) or group_size < 1:
            raise ActivationScalingError("group_size must be a positive int")
        if alpha is not None and (not _is_number(alpha)
                                  or not math.isfinite(alpha)
                                  or not 0.0 <= alpha <= 1.0):
            raise ActivationScalingError("alpha must be finite in [0, 1]")
        if not _is_number(clip) or not math.isfinite(clip) or clip < 1.0:
            raise ActivationScalingError("clip must be finite and >= 1")
        self.bits = bits
        self.group_size = group_size
        self.alpha = None if alpha is None else float(alpha)
        self.clip = float(clip)
        self._qmax = (1 << (bits - 1)) - 1

    # -- validation helpers -------------------------------------------------
    @staticmethod
    def _validate_matrix(W):
        if not isinstance(W, (list, tuple)) or not W:
            raise ActivationScalingError("W must be a non-empty sequence of rows")
        cols = None
        out = []
        for row in W:
            if not isinstance(row, (list, tuple)) or not row:
                raise ActivationScalingError("each row must be non-empty")
            if cols is None:
                cols = len(row)
            elif len(row) != cols:
                raise ActivationScalingError("W is ragged")
            vals = []
            for v in row:
                if not _is_number(v) or not math.isfinite(v):
                    raise ActivationScalingError("W entries must be finite numbers")
                vals.append(float(v))
            out.append(vals)
        return out, len(out), cols

    @staticmethod
    def _validate_act(a, cols):
        if not isinstance(a, (list, tuple)) or len(a) != cols:
            raise ActivationScalingError(
                "act_scale length must equal number of columns")
        out = []
        for v in a:
            if not _is_number(v) or not math.isfinite(v) or v <= 0:
                raise ActivationScalingError(
                    "act_scale entries must be finite and > 0")
            out.append(float(v))
        return out

    def _channel_scales(self, a, alpha):
        geo = math.exp(sum(math.log(v) for v in a) / len(a))
        lo, hi = 1.0 / self.clip, self.clip
        return [min(hi, max(lo, (v / geo) ** alpha)) for v in a]

    def _quantize(self, W, s):
        """Return codes, group_scales, and per-element delta (W - W_hat)."""
        rows, cols = len(W), len(W[0])
        g = self.group_size
        ngroups = (cols + g - 1) // g
        codes, scales, deltas = [], [], []
        for i in range(rows):
            row_codes, row_scales, row_delta = [], [], []
            for gi in range(ngroups):
                j0, j1 = gi * g, min(cols, (gi + 1) * g)
                peak = max(abs(W[i][j] * s[j]) for j in range(j0, j1))
                scale = peak / self._qmax if peak > 0 else 0.0
                row_scales.append(scale)
                for j in range(j0, j1):
                    if scale == 0.0:
                        code = 0
                    else:
                        code = int(round(W[i][j] * s[j] / scale))
                        code = max(-self._qmax, min(self._qmax, code))
                    row_codes.append(code)
                    w_hat = code * scale / s[j] if scale else 0.0
                    row_delta.append(W[i][j] - w_hat)
            codes.append(tuple(row_codes))
            scales.append(tuple(row_scales))
            deltas.append(row_delta)
        return tuple(codes), tuple(scales), deltas

    @staticmethod
    def _weighted_error(deltas, a):
        return sum(a[j] * a[j] * d * d
                   for row in deltas for j, d in enumerate(row))

    # -- public API ---------------------------------------------------------
    def encode(self, W, act_scale) -> ScaledEntry:
        W, rows, cols = self._validate_matrix(W)
        a = self._validate_act(act_scale, cols)
        grid = [self.alpha] if self.alpha is not None \
            else [0.0, 0.25, 0.5, 0.75, 1.0]
        best = None
        baseline = None
        for alpha in grid:
            s = self._channel_scales(a, alpha)
            codes, scales, deltas = self._quantize(W, s)
            obj = self._weighted_error(deltas, a)
            if alpha == 0.0:
                baseline = obj
            # Strict improvement only: ties keep the smaller alpha
            # (grid is ascending; alpha=0 baseline preferred on ties).
            if best is None or obj < best[0]:
                best = (obj, alpha, s, codes, scales, deltas)
        if baseline is None:  # caller fixed alpha > 0: still report baseline
            s0 = self._channel_scales(a, 0.0)
            _, _, d0 = self._quantize(W, s0)
            baseline = self._weighted_error(d0, a)
        obj, alpha, s, codes, scales, deltas = best
        residual_l2 = math.sqrt(sum(d * d for row in deltas for d in row))
        max_abs = max((abs(d) for row in deltas for d in row), default=0.0)
        weighted_row_l1 = tuple(
            sum(a[j] * abs(d) for j, d in enumerate(row)) for row in deltas)
        return ScaledEntry(
            rows=rows, cols=cols, bits=self.bits,
            group_size=self.group_size, alpha=alpha, codes=codes,
            group_scales=scales, channel_scales=tuple(s),
            weighted_error=obj, baseline_weighted_error=baseline,
            residual_l2=residual_l2, max_abs_error=max_abs,
            weighted_row_l1=weighted_row_l1, dense_materialized=0)

    def _validate_entry(self, e):
        if not isinstance(e, ScaledEntry):
            raise ActivationScalingError("entry must be a ScaledEntry")
        if e.bits != self.bits or e.group_size != self.group_size:
            raise ActivationScalingError("entry bits/group_size mismatch")
        if not isinstance(e.rows, int) or not isinstance(e.cols, int) \
                or e.rows < 1 or e.cols < 1:
            raise ActivationScalingError("entry dims invalid")
        ngroups = (e.cols + e.group_size - 1) // e.group_size
        if len(e.codes) != e.rows or len(e.group_scales) != e.rows \
                or len(e.channel_scales) != e.cols \
                or len(e.weighted_row_l1) != e.rows:
            raise ActivationScalingError("entry shapes inconsistent")
        for v in e.channel_scales:
            if not _is_number(v) or not math.isfinite(v) or v <= 0:
                raise ActivationScalingError("channel_scales must be > 0")
        for i in range(e.rows):
            if len(e.codes[i]) != e.cols \
                    or len(e.group_scales[i]) != ngroups:
                raise ActivationScalingError("entry row shapes inconsistent")
            for sc in e.group_scales[i]:
                if not _is_number(sc) or not math.isfinite(sc) or sc < 0:
                    raise ActivationScalingError("group scale invalid")
            for c in e.codes[i]:
                if not isinstance(c, int) or isinstance(c, bool) \
                        or not -self._qmax <= c <= self._qmax:
                    raise ActivationScalingError("code out of range")

    def matvec(self, entry, x):
        """y_hat = dequant(W diag(s)) (x / s), streamed row/group-wise."""
        self._validate_entry(entry)
        if not isinstance(x, (list, tuple)) or len(x) != entry.cols:
            raise ActivationScalingError("x length must equal cols")
        xs = []
        for v in x:
            if not _is_number(v) or not math.isfinite(v):
                raise ActivationScalingError("x entries must be finite numbers")
            xs.append(float(v))
        scaled_x = [xs[j] / entry.channel_scales[j]
                    for j in range(entry.cols)]
        g = entry.group_size
        y = []
        for i in range(entry.rows):
            total = 0.0
            for gi, scale in enumerate(entry.group_scales[i]):
                if scale == 0.0:
                    continue
                j0 = gi * g
                j1 = min(entry.cols, j0 + g)
                acc = 0.0
                for j in range(j0, j1):
                    acc += entry.codes[i][j] * scaled_x[j]
                total += scale * acc
            y.append(total)
        return y

    @staticmethod
    def matvec_error_bound(entry, kappa):
        """Per-row bound |y_i - y_hat_i| <= kappa * weighted_row_l1[i],
        valid only under the caller's assumption |x_j| <= kappa * a_j
        for the calibration magnitudes a used at encode time."""
        if not isinstance(entry, ScaledEntry):
            raise ActivationScalingError("entry must be a ScaledEntry")
        if not _is_number(kappa) or not math.isfinite(kappa) or kappa < 0:
            raise ActivationScalingError("kappa must be finite and >= 0")
        return [kappa * v for v in entry.weighted_row_l1]

    @staticmethod
    def byte_plan(entry):
        """Modelled packed bytes (formula only; codes are unpacked here).
        Counts channel scales as fp16/col -- foldable into a preceding
        norm gain in an integrated model, counted anyway (conservative).
        Calibration magnitudes a_j are encode-only and not counted."""
        if not isinstance(entry, ScaledEntry):
            raise ActivationScalingError("entry must be a ScaledEntry")
        ngroups = (entry.cols + entry.group_size - 1) // entry.group_size
        code_bytes = (entry.rows * entry.cols * entry.bits + 7) // 8
        scale_bytes = entry.rows * ngroups * 2        # fp16 group scales
        channel_bytes = entry.cols * 2                # fp16 s_j
        header = 16
        return {
            "code_bytes": code_bytes,
            "group_scale_bytes": scale_bytes,
            "channel_scale_bytes": channel_bytes,
            "header_bytes": header,
            "total_bytes": code_bytes + scale_bytes + channel_bytes + header,
            "dense_materialized": 0,
        }
