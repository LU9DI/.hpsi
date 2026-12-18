"""Opt-in sigma-delta (error-diffusion / noise-shaped) weight quantization.

Standalone reference slice (stdlib only, nothing imports this by default).

Idea: round-to-nearest (RTN) quantization error is roughly white along a
weight row, so its dot product with a smooth / DC-heavy activation vector
accumulates like a random walk.  First-order sigma-delta quantization
feeds each rounding residual into the next weight of the row:

    v_i = w_i / scale + alpha * carry_{i-1}
    c_i = round(v_i)                      (integer code, stored)
    carry_i = v_i - c_i                   (in [-0.5, 0.5] LSB)

With ``alpha = 1`` the error ``e_i = c_i - w_i/scale`` telescopes:
``sum_{i<=k} e_i = -carry_k``, hence **every prefix sum of the error is
bounded by 0.5 LSB regardless of row length** (the certificate checked
in the tests).  The quantization noise is shaped to high frequencies:
output error collapses for constant/smooth activations and *grows* for
iid or alternating activations, and pointwise weight MSE grows too.
That tradeoff is the point of this slice; it is measured, not hidden.

``alpha = 0`` is plain RTN.  ``select_alpha`` chooses alpha from a small
grid by matvec MSE on caller-supplied calibration activations and
falls back to ``alpha = 0`` unless the best alpha beats RTN by a
declared margin, so uncorrelated activations keep the default exactly.

Distinct from GPTQ-style quantization (night43: Hessian-weighted error
compensation into *remaining* weights, needs calibration Hessian) and
AdaRound-style rounding (night57: learned rounding variables): here the
feedback coefficient is fixed, calibration-free for the quantizer
itself, and the guarantee is the exact prefix bound above.  Same code
width and same per-row scale storage as RTN; no extra bytes per weight
(alpha is one scalar per tensor, chosen by the selector).

Fail-closed: strict opt-in (``enabled=True`` exactly), strict types
(bools rejected), finite values only, size caps, and for ``alpha > 0``
the scale carries 0.5 LSB of headroom (``max/(qmax-0.5)``) so the
carry can never saturate a code -- saturation is counted and reported
and voids the certificate instead of silently corrupting it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_ROW = 1 << 20            # 1 Mi weights per row (reference cap)
MAX_ROWS = 4096
MAX_CALIBRATION = 1024
MIN_CALIBRATION = 8
ALLOWED_BITS = (2, 3, 4, 8)
DEFAULT_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


class SigmaDeltaError(ValueError):
    """Raised for any invalid input (fail-closed)."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise SigmaDeltaError("opt-in required: pass enabled=True exactly")


def _check_bits(bits: object) -> int:
    if type(bits) is not int or bits not in ALLOWED_BITS:
        raise SigmaDeltaError(f"bits must be one of {ALLOWED_BITS}")
    return bits


def _check_alpha(alpha: object) -> float:
    if type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise SigmaDeltaError("alpha must be a finite number in [0, 1]")
    a = float(alpha)
    if not 0.0 <= a <= 1.0:
        raise SigmaDeltaError("alpha must be in [0, 1]")
    return a


def _check_vector(values: object, name: str, cap: int) -> list[float]:
    if type(values) not in (list, tuple):
        raise SigmaDeltaError(f"{name} must be a list/tuple of numbers")
    if len(values) == 0:
        raise SigmaDeltaError(f"{name} must not be empty")
    if len(values) > cap:
        raise SigmaDeltaError(f"{name} exceeds cap {cap}")
    out: list[float] = []
    for v in values:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise SigmaDeltaError(f"{name} entries must be finite numbers")
        out.append(float(v))
    return out


@dataclass(frozen=True)
class QuantizedRow:
    codes: tuple[int, ...]
    scale: float
    bits: int
    alpha: float
    saturated: int            # codes clamped to range (0 by construction)
    final_carry_lsb: float
    max_prefix_error_lsb: float   # max |sum_{i<=k} e_i| over prefixes
    weight_mse: float
    certificate_valid: bool   # alpha==1 and saturated==0 -> prefix <= 0.5


def quantize_row(values, *, bits: int = 4, alpha: float = 1.0,
                 enabled: bool = False) -> QuantizedRow:
    """Quantize one weight row with first-order error diffusion."""
    _require_enabled(enabled)
    bits = _check_bits(bits)
    alpha = _check_alpha(alpha)
    w = _check_vector(values, "values", MAX_ROW)
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    peak = max(abs(x) for x in w)
    if peak == 0.0:
        scale = 1.0
    elif alpha > 0.0:
        # 0.5 LSB headroom: |w/scale| <= qmax-0.5 and |carry| <= 0.5, so
        # round(v) can never leave [qmin, qmax]; no saturation, ever.
        scale = peak / (qmax - 0.5)
    else:
        scale = peak / qmax
    codes: list[int] = []
    carry = 0.0
    saturated = 0
    prefix = 0.0
    max_prefix = 0.0
    sq = 0.0
    for x in w:
        v = x / scale + alpha * carry
        c = math.floor(v + 0.5)
        if c > qmax:
            c = qmax
            saturated += 1
        elif c < qmin:
            c = qmin
            saturated += 1
        codes.append(c)
        carry = v - c
        err_lsb = c - x / scale
        prefix += err_lsb
        if abs(prefix) > max_prefix:
            max_prefix = abs(prefix)
        sq += (c * scale - x) ** 2
    return QuantizedRow(
        codes=tuple(codes), scale=scale, bits=bits, alpha=alpha,
        saturated=saturated, final_carry_lsb=carry,
        max_prefix_error_lsb=max_prefix,
        weight_mse=sq / len(w),
        certificate_valid=(alpha == 1.0 and saturated == 0),
    )


def dequantize_row(codes, scale, *, bits: int = 4,
                   enabled: bool = False) -> list[float]:
    _require_enabled(enabled)
    bits = _check_bits(bits)
    if type(scale) not in (int, float) or not math.isfinite(scale) \
            or scale <= 0:
        raise SigmaDeltaError("scale must be a positive finite number")
    if type(codes) not in (list, tuple) or len(codes) == 0 \
            or len(codes) > MAX_ROW:
        raise SigmaDeltaError("codes must be a non-empty list/tuple within cap")
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    out = []
    for c in codes:
        if type(c) is not int or not qmin <= c <= qmax:
            raise SigmaDeltaError("code out of range for bits")
        out.append(c * float(scale))
    return out


def quantize_matrix(rows, *, bits: int = 4, alpha: float = 1.0,
                    enabled: bool = False) -> list[QuantizedRow]:
    _require_enabled(enabled)
    if type(rows) not in (list, tuple) or len(rows) == 0 \
            or len(rows) > MAX_ROWS:
        raise SigmaDeltaError("rows must be a non-empty list/tuple within cap")
    out = [quantize_row(r, bits=bits, alpha=alpha, enabled=True)
           for r in rows]
    width = len(out[0].codes)
    if any(len(r.codes) != width for r in out):
        raise SigmaDeltaError("all rows must have the same length")
    return out


@dataclass(frozen=True)
class AlphaSelection:
    alpha: float
    scores: tuple[tuple[float, float], ...]  # (alpha, calibration out MSE)
    rtn_mse: float
    best_mse: float
    improvement_ratio: float  # rtn_mse / best_mse (>=1 means SD helps)
    fell_back_to_rtn: bool


def select_alpha(rows, calibration, *, bits: int = 4,
                 alphas=DEFAULT_ALPHAS, min_improvement: float = 1.05,
                 enabled: bool = False) -> AlphaSelection:
    """Pick alpha by calibration matvec MSE; default RTN unless it wins.

    ``calibration`` is a list of activation vectors (same width as the
    rows).  Fewer than MIN_CALIBRATION vectors, ragged shapes or
    non-finite entries raise instead of guessing.
    """
    _require_enabled(enabled)
    bits = _check_bits(bits)
    if type(min_improvement) not in (int, float) \
            or not math.isfinite(min_improvement) or min_improvement < 1.0:
        raise SigmaDeltaError("min_improvement must be finite and >= 1")
    if type(alphas) not in (list, tuple) or len(alphas) == 0:
        raise SigmaDeltaError("alphas must be a non-empty list/tuple")
    grid = sorted({_check_alpha(a) for a in alphas} | {0.0})
    if type(rows) not in (list, tuple) or len(rows) == 0 \
            or len(rows) > MAX_ROWS:
        raise SigmaDeltaError("rows must be a non-empty list/tuple within cap")
    w_rows = [_check_vector(r, "row", MAX_ROW) for r in rows]
    width = len(w_rows[0])
    if any(len(r) != width for r in w_rows):
        raise SigmaDeltaError("all rows must have the same length")
    if type(calibration) not in (list, tuple) \
            or len(calibration) < MIN_CALIBRATION \
            or len(calibration) > MAX_CALIBRATION:
        raise SigmaDeltaError(
            f"calibration needs {MIN_CALIBRATION}..{MAX_CALIBRATION} vectors")
    acts = [_check_vector(a, "calibration vector", MAX_ROW)
            for a in calibration]
    if any(len(a) != width for a in acts):
        raise SigmaDeltaError("calibration width must match row width")
    exact = [[sum(wi * xi for wi, xi in zip(row, act)) for act in acts]
             for row in w_rows]
    scores: list[tuple[float, float]] = []
    for alpha in grid:
        qrows = quantize_matrix(w_rows, bits=bits, alpha=alpha, enabled=True)
        total = 0.0
        count = 0
        for qi, row_exact in zip(qrows, exact):
            dq = [c * qi.scale for c in qi.codes]
            for act, y in zip(acts, row_exact):
                approx = sum(d * xi for d, xi in zip(dq, act))
                total += (approx - y) ** 2
                count += 1
        scores.append((alpha, total / count))
    rtn_mse = dict(scores)[0.0]
    best_alpha, best_mse = min(scores, key=lambda s: (s[1], s[0]))
    ratio = (rtn_mse / best_mse) if best_mse > 0 else float("inf")
    if best_alpha == 0.0 or ratio < float(min_improvement):
        return AlphaSelection(0.0, tuple(scores), rtn_mse, best_mse,
                              ratio, True)
    return AlphaSelection(best_alpha, tuple(scores), rtn_mse, best_mse,
                          ratio, False)
