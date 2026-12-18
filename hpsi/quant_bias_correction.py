"""HPSI night65 — post-quantization mean/bias correction folded into bias.

Idea (opt-in, default off, fail-closed)
---------------------------------------
Quantizing a weight matrix W -> Wq introduces a *systematic* output error,
not just noise: for input x with calibration mean mu = E[x],

    E[(W - Wq) x] = (W - Wq) mu  !=  0   in general.

That mean error can be cancelled exactly (in expectation over the
calibration distribution) by folding it into the layer bias:

    b' = b + (W - Wq) mu

Runtime cost is zero: the corrected bias replaces the original bias, the
quantized weights are untouched, and no decompression or extra matvec is
added.  This lets a more aggressive quantization keep the same *mean*
output, which is the HPSI goal (smaller resident weights, same behaviour).

Honest limits (measured in the benchmark, not hidden):
  * Only the mean error is removed.  Output *variance* of the error is
    unchanged — this is not a substitute for better quantization.
  * With zero-mean activations (mu = 0) the correction is exactly zero:
    no gain at all.
  * If the deployment activation mean drifts away from the calibration
    mean, the folded correction can *hurt*.  A drift guard is provided
    and the correction magnitude is capped fail-closed.

Stdlib only.  No model download, no I/O, deterministic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

Matrix = list[list[float]]
Vector = list[float]


@dataclass(frozen=True)
class BiasCorrectionConfig:
    """Strict opt-in: disabled by default, behaviour unchanged when off."""

    enabled: bool = False
    # Fail-closed cap: refuse a correction larger than this in any channel.
    # A huge correction almost certainly means bad calibration data.
    max_abs_correction: float = 1.0
    # Minimum calibration samples required to trust an estimated mean.
    min_calibration_samples: int = 32
    # Max allowed relative drift between calibration and live mean.
    max_mean_drift: float = 0.25

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be bool")
        if not math.isfinite(self.max_abs_correction) or self.max_abs_correction <= 0:
            raise ValueError("max_abs_correction must be positive and finite")
        if self.min_calibration_samples < 1:
            raise ValueError("min_calibration_samples must be >= 1")
        if not math.isfinite(self.max_mean_drift) or self.max_mean_drift < 0:
            raise ValueError("max_mean_drift must be >= 0 and finite")


def _check_matrix(m: Matrix, name: str) -> tuple[int, int]:
    if not isinstance(m, list) or not m:
        raise ValueError(f"{name} must be a non-empty list of rows")
    width = None
    for row in m:
        if not isinstance(row, list) or not row:
            raise ValueError(f"{name} rows must be non-empty lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(f"{name} must be rectangular")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"{name} entries must be finite numbers")
    return len(m), width  # type: ignore[return-value]


def _check_vector(v: Vector, length: int, name: str) -> None:
    if not isinstance(v, list) or len(v) != length:
        raise ValueError(f"{name} must be a list of length {length}")
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(f"{name} entries must be finite numbers")


def estimate_activation_mean(samples: list[Vector],
                             config: BiasCorrectionConfig) -> Vector:
    """Calibration mean mu = E[x]; fail-closed on too few samples."""
    config.validate()
    if not isinstance(samples, list) or len(samples) < config.min_calibration_samples:
        raise ValueError(
            f"need >= {config.min_calibration_samples} calibration samples, "
            f"got {len(samples) if isinstance(samples, list) else 'non-list'}")
    rows, cols = _check_matrix(samples, "samples")
    return [sum(samples[r][c] for r in range(rows)) / rows for c in range(cols)]


def check_mean_drift(mu_calibration: Vector, mu_live: Vector,
                     config: BiasCorrectionConfig) -> float:
    """Relative drift ||mu_live-mu_cal|| / (||mu_cal||+eps); raise if over cap."""
    config.validate()
    if not isinstance(mu_calibration, list) or not mu_calibration:
        raise ValueError("mu_calibration must be a non-empty list")
    _check_vector(mu_calibration, len(mu_calibration), "mu_calibration")
    _check_vector(mu_live, len(mu_calibration), "mu_live")
    num = math.sqrt(sum((a - b) ** 2 for a, b in zip(mu_live, mu_calibration)))
    den = math.sqrt(sum(a * a for a in mu_calibration)) + 1e-12
    drift = num / den
    if drift > config.max_mean_drift:
        raise ValueError(
            f"activation mean drift {drift:.4f} exceeds cap "
            f"{config.max_mean_drift}; refusing stale correction (fail-closed)")
    return drift


def compute_bias_correction(w: Matrix, w_quantized: Matrix, mu: Vector,
                            config: BiasCorrectionConfig) -> Vector:
    """delta_b = (W - Wq) mu.  Returns zeros when disabled (default)."""
    config.validate()
    rows, cols = _check_matrix(w, "w")
    rows_q, cols_q = _check_matrix(w_quantized, "w_quantized")
    if (rows, cols) != (rows_q, cols_q):
        raise ValueError(f"shape mismatch: w {(rows, cols)} vs w_quantized {(rows_q, cols_q)}")
    _check_vector(mu, cols, "mu")
    if not config.enabled:
        return [0.0] * rows
    delta = [sum((w[r][c] - w_quantized[r][c]) * mu[c] for c in range(cols))
             for r in range(rows)]
    worst = max(abs(d) for d in delta)
    if worst > config.max_abs_correction:
        raise ValueError(
            f"correction magnitude {worst:.6g} exceeds cap "
            f"{config.max_abs_correction}; refusing (fail-closed, "
            "likely bad calibration or mismatched weights)")
    return delta


def corrected_bias(bias: Vector, w: Matrix, w_quantized: Matrix, mu: Vector,
                   config: BiasCorrectionConfig) -> Vector:
    """b' = b + (W - Wq) mu.  Disabled config returns a copy of b unchanged."""
    rows, _ = _check_matrix(w, "w")
    _check_vector(bias, rows, "bias")
    delta = compute_bias_correction(w, w_quantized, mu, config)
    return [b + d for b, d in zip(bias, delta)]


def symmetric_quantize_rows(w: Matrix, bits: int) -> Matrix:
    """Demo-only per-row symmetric quantizer so the slice is self-contained.

    The correction itself is codec-agnostic: any Wq (GPTQ, AWQ, MX, ...)
    can be passed to corrected_bias().  This helper is not a new codec.
    """
    rows, cols = _check_matrix(w, "w")
    if isinstance(bits, bool) or not isinstance(bits, int) or not 2 <= bits <= 8:
        raise ValueError("bits must be an int in [2, 8]")
    qmax = (1 << (bits - 1)) - 1
    out: Matrix = []
    for r in range(rows):
        scale = max(abs(v) for v in w[r]) / qmax if any(w[r]) else 1.0
        out.append([max(-qmax, min(qmax, round(v / scale))) * scale for v in w[r]])
    return out


def output_error_stats(w: Matrix, w_quantized: Matrix, bias: Vector,
                       bias_corrected: Vector, samples: list[Vector]) -> dict:
    """Mean/MSE of (W x + b) - (Wq x + b') over samples. Pure measurement."""
    rows, cols = _check_matrix(w, "w")
    if _check_matrix(w_quantized, "w_quantized") != (rows, cols):
        raise ValueError("shape mismatch")
    _check_vector(bias, rows, "bias")
    _check_vector(bias_corrected, rows, "bias_corrected")
    n, sample_cols = _check_matrix(samples, "samples")
    if sample_cols != cols:
        raise ValueError("sample width mismatch")
    mean_err = [0.0] * rows
    sq = 0.0
    for x in samples:
        for r in range(rows):
            err = (sum((w[r][c] - w_quantized[r][c]) * x[c] for c in range(cols))
                   + bias[r] - bias_corrected[r])
            mean_err[r] += err / n
            sq += err * err
    return {
        "mean_abs_mean_error": sum(abs(e) for e in mean_err) / rows,
        "mse": sq / (n * rows),
        "samples": n,
        "channels": rows,
    }
