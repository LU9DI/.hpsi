"""Opt-in cross-layer equalization (CLE) planner for a weight pair.

Standalone, stdlib-only, fail-closed. Nothing in the project imports
this module; the project default is unchanged.

Idea (Nagel et al., data-free quantization): for two consecutive linear
layers separated by a positively homogeneous degree-1 activation
``f(s * z) == s * f(z)`` for ``s > 0`` (ReLU, leaky-ReLU with
``alpha >= 0``, identity), rescaling channel ``i`` of the first layer
by ``1 / s_i`` (weights *and* bias) and column ``i`` of the second
layer by ``s_i`` leaves the composed function mathematically
unchanged, while the per-channel weight ranges of the two layers can
be made equal: with ranges ``r1_i`` (row ``i`` of ``W1``) and ``r2_i``
(column ``i`` of ``W2``), choosing ``s_i = sqrt(r1_i / r2_i)`` gives
``r1_i / s_i == r2_i * s_i``. Balanced ranges are what a later
per-tensor quantizer wants; this module does NOT quantize and makes
no quality/PPL/latency claim. It only plans, certifies exact
equivalence on deterministic probes, and refuses when it cannot.

Refusals (fail-closed, ``EqualizationRefused``):
- activation not positively homogeneous degree-1 (gelu, silu/swiglu,
  sigmoid, tanh, softmax, unknown names, leaky alpha < 0 or >= 1 is
  allowed only as declared: alpha must satisfy ``0 <= alpha < 1``;
  alpha == 1 is identity, use ``"identity"``);
- shape mismatch, empty matrices, non-numeric/bool/non-finite entries;
- a zero weight range in any channel (constant row/column: the scale
  is undefined, we refuse instead of guessing ``s = 1``);
- a scale outside the declared bounds ``[min_scale, max_scale]``
  (guards float32 overflow/underflow in a real deployment);
- no strict improvement of the declared imbalance metric by at least
  ``min_improvement`` (already-balanced pairs are refused, honestly);
- the exact-equivalence probe check exceeding the declared tolerance.

Storage honesty: parameter count is unchanged and the scales are
folded into the weights, so extra storage is zero -- but CLE alone
saves no bytes. Any benefit is downstream (quantizability) and is
not measured here.

Applicability honesty: modern LLM MLPs use SiLU/SwiGLU/GELU, which
are NOT positively homogeneous, so this planner refuses them. It
applies to ReLU-family blocks (older MLPs, vision towers, some
encoders), not directly to a Llama-style MLP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "EqualizationRefused",
    "EqualizationPlan",
    "equalize_pair",
    "forward_pair",
    "SUPPORTED_ACTIVATIONS",
]

SUPPORTED_ACTIVATIONS = ("relu", "leaky_relu", "identity")


class EqualizationRefused(ValueError):
    """Raised whenever equalization cannot be certified. Fail-closed."""


@dataclass(frozen=True)
class EqualizationPlan:
    w1: tuple[tuple[float, ...], ...]
    b1: tuple[float, ...]
    w2: tuple[tuple[float, ...], ...]
    scales: tuple[float, ...]
    activation: str
    alpha: float
    imbalance_before: float
    imbalance_after: float
    max_probe_abs_diff: float
    parameter_count: int
    extra_storage_bytes_folded: int = 0


def _check_matrix(name, m):
    if not isinstance(m, (list, tuple)) or len(m) == 0:
        raise EqualizationRefused(f"{name}: empty or not a sequence of rows")
    width = None
    rows = []
    for r, row in enumerate(m):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise EqualizationRefused(f"{name}[{r}]: empty or not a sequence")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise EqualizationRefused(f"{name}: ragged rows")
        out = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise EqualizationRefused(f"{name}: non-numeric entry {v!r}")
            fv = float(v)
            if not math.isfinite(fv):
                raise EqualizationRefused(f"{name}: non-finite entry")
            out.append(fv)
        rows.append(tuple(out))
    return tuple(rows)


def _check_vector(name, v, length):
    if not isinstance(v, (list, tuple)) or len(v) != length:
        raise EqualizationRefused(f"{name}: length must be {length}")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise EqualizationRefused(f"{name}: non-numeric entry {x!r}")
        fx = float(x)
        if not math.isfinite(fx):
            raise EqualizationRefused(f"{name}: non-finite entry")
        out.append(fx)
    return tuple(out)


def _activate(z, activation, alpha):
    if activation == "relu":
        return z if z > 0.0 else 0.0
    if activation == "leaky_relu":
        return z if z > 0.0 else alpha * z
    return z  # identity


def forward_pair(w1, b1, w2, x, activation="relu", alpha=0.0):
    """Reference forward: W2 @ act(W1 @ x + b1). No bias on layer 2
    (a layer-2 bias is untouched by CLE and can be added by caller)."""
    if activation not in SUPPORTED_ACTIVATIONS:
        raise EqualizationRefused(f"unsupported activation {activation!r}")
    hidden = []
    for row, bias in zip(w1, b1):
        if len(row) != len(x):
            raise EqualizationRefused("forward_pair: input width mismatch")
        z = bias + sum(w * xi for w, xi in zip(row, x))
        hidden.append(_activate(z, activation, alpha))
    return tuple(
        sum(w * h for w, h in zip(row, hidden)) for row in w2
    )


def _ranges(w1, w2, channels):
    r1 = [max(row) - min(row) for row in w1]
    r2 = []
    for i in range(channels):
        col = [row[i] for row in w2]
        r2.append(max(col) - min(col))
    return r1, r2


def _imbalance(r1, r2):
    """Global max range / global min range across both layers."""
    all_r = r1 + r2
    return max(all_r) / min(all_r)


def _probes(width, count=32):
    """Deterministic LCG probes in [-2, 2); no RNG state, no seed I/O."""
    state = 0x2545F491
    probes = []
    for _ in range(count):
        vec = []
        for _ in range(width):
            state = (1103515245 * state + 12345) % (1 << 31)
            vec.append(4.0 * (state / (1 << 31)) - 2.0)
        probes.append(tuple(vec))
    return probes


def equalize_pair(
    w1,
    b1,
    w2,
    *,
    activation="relu",
    alpha=0.0,
    min_improvement=1.5,
    min_scale=1e-6,
    max_scale=1e6,
    probe_tol=1e-9,
):
    """Plan + certify CLE for ``W2 @ act(W1 @ x + b1)``.

    ``w1``: (channels, in) rows; ``b1``: (channels,); ``w2``:
    (out, channels) rows. Returns an :class:`EqualizationPlan` with
    scales folded in, or raises :class:`EqualizationRefused`.
    """
    if activation not in SUPPORTED_ACTIVATIONS:
        raise EqualizationRefused(
            f"activation {activation!r} is not positively homogeneous "
            f"degree-1; supported: {SUPPORTED_ACTIVATIONS}. "
            "gelu/silu/swiglu/sigmoid/tanh are refused by design."
        )
    if activation == "leaky_relu":
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
                or not math.isfinite(float(alpha)) \
                or not (0.0 <= float(alpha) < 1.0):
            raise EqualizationRefused(
                "leaky_relu alpha must satisfy 0 <= alpha < 1 "
                "(alpha == 1 is identity; negative alpha breaks homogeneity)"
            )
        alpha = float(alpha)
    elif alpha not in (0, 0.0):
        raise EqualizationRefused("alpha is only meaningful for leaky_relu")
    if not (math.isfinite(min_improvement) and min_improvement > 1.0):
        raise EqualizationRefused("min_improvement must be finite and > 1")
    if not (0.0 < min_scale <= 1.0 <= max_scale
            and math.isfinite(min_scale) and math.isfinite(max_scale)):
        raise EqualizationRefused("scale bounds must satisfy 0 < min <= 1 <= max")
    if not (math.isfinite(probe_tol) and probe_tol > 0.0):
        raise EqualizationRefused("probe_tol must be finite and > 0")

    w1 = _check_matrix("w1", w1)
    w2 = _check_matrix("w2", w2)
    channels = len(w1)
    if len(w2[0]) != channels:
        raise EqualizationRefused(
            f"w2 width {len(w2[0])} != channels {channels}"
        )
    b1 = _check_vector("b1", b1, channels)

    r1, r2 = _ranges(w1, w2, channels)
    for i in range(channels):
        if r1[i] == 0.0 or r2[i] == 0.0:
            raise EqualizationRefused(
                f"channel {i}: zero weight range "
                f"(r1={r1[i]}, r2={r2[i]}); scale undefined, refusing"
            )

    scales = []
    for i in range(channels):
        s = math.sqrt(r1[i] / r2[i])
        if not (min_scale <= s <= max_scale):
            raise EqualizationRefused(
                f"channel {i}: scale {s:.6g} outside declared bounds "
                f"[{min_scale:g}, {max_scale:g}]"
            )
        scales.append(s)

    before = _imbalance(r1, r2)
    r1_after = [r1[i] / scales[i] for i in range(channels)]
    r2_after = [r2[i] * scales[i] for i in range(channels)]
    after = _imbalance(r1_after, r2_after)
    if before / after < min_improvement:
        raise EqualizationRefused(
            f"imbalance {before:.6g} -> {after:.6g} improves only "
            f"{before / after:.4g}x < declared {min_improvement:g}x; "
            "pair is already balanced enough, refusing"
        )

    w1_new = tuple(
        tuple(v / scales[i] for v in row) for i, row in enumerate(w1)
    )
    b1_new = tuple(b1[i] / scales[i] for i in range(channels))
    w2_new = tuple(
        tuple(v * scales[j] for j, v in enumerate(row)) for row in w2
    )
    for name, m in (("w1_new", w1_new), ("w2_new", w2_new)):
        for row in m:
            for v in row:
                if not math.isfinite(v):
                    raise EqualizationRefused(f"{name}: non-finite after scaling")

    # Exact-equivalence certificate on deterministic probes. Tolerance
    # is scaled by output magnitude so large-but-exact pairs pass.
    max_diff = 0.0
    for x in _probes(len(w1[0])):
        y_old = forward_pair(w1, b1, w2, x, activation, alpha)
        y_new = forward_pair(w1_new, b1_new, w2_new, x, activation, alpha)
        scale_ref = max(1.0, max(abs(v) for v in y_old))
        diff = max(abs(a - b) for a, b in zip(y_old, y_new))
        max_diff = max(max_diff, diff)
        if diff > probe_tol * scale_ref:
            raise EqualizationRefused(
                f"probe equivalence failed: diff {diff:.6g} > "
                f"{probe_tol:g} * {scale_ref:.6g}"
            )

    params = sum(len(r) for r in w1) + channels + sum(len(r) for r in w2)
    return EqualizationPlan(
        w1=w1_new,
        b1=b1_new,
        w2=w2_new,
        scales=tuple(scales),
        activation=activation,
        alpha=alpha,
        imbalance_before=before,
        imbalance_after=after,
        max_probe_abs_diff=max_diff,
        parameter_count=params,
        extra_storage_bytes_folded=0,
    )
