"""Opt-in certified layer-skip planner for streamed decode (HPSI night41).

Gap: every queued slice still *reads* every layer's tiles for every
token.  Some residual layers barely change the hidden state for a given
token; skipping such a layer means its tiles are never read or
decompressed at all -- the largest possible IO saving.  Unverified
skipping (early-exit heuristics) can silently change the output token,
which violates HPSI's "the AI must work the same" objective.

This module makes skipping *certified or recomputed*:

* The caller supplies, per layer, a certified affine bound on the
  residual branch, ``||delta_l(h)||_2 <= a_l*||h||_2 + b_l``, a
  Lipschitz constant ``Lip_l`` of the full layer map ``h -> h+delta_l(h)``,
  and the tile bytes that skipping would avoid reading.  Deriving those
  constants from real weights (spectral/Frobenius norms) is the caller's
  job and is NOT done here.
* ``plan_skip`` greedily selects layers to skip (best bytes-saved per
  unit of certified logit perturbation first) such that the exact
  sequential perturbation bound stays within a caller epsilon budget:

      evaluated layer:  e <- Lip_l * e
      skipped layer:    e <- e + a_l*H_l + b_l
      H_{l+1} <= (1 + a_l)*H_l + b_l        (full-network norm bound)
      |delta logit_i| <= head_row_norm * e_final   for every logit i

* After the (cheaper) skipped forward pass, ``certificate.certifies(margin)``
  checks the observed top-1/top-2 logit margin: if ``margin > 2*bound``
  the argmax is *provably identical* to the full network; otherwise the
  caller must recompute with all layers (exact fallback).  No silent
  quality loss is possible under the caller's stated bounds.

Stdlib only, opt-in strict, fail-closed, dense_materialized=0 (the
planner holds O(layers) scalars and never touches weights).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


class LayerSkipError(ValueError):
    """Raised on any invalid input; no partial plan is returned."""


def _finite_nonneg(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LayerSkipError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value < 0.0:
        raise LayerSkipError(f"{name} must be finite and >= 0")
    return value


@dataclass(frozen=True)
class LayerSpec:
    """Caller-certified constants for one residual layer."""

    name: str
    residual_a: float      # ||delta(h)|| <= a*||h|| + b
    residual_b: float
    lipschitz: float       # Lip of h -> h + delta(h)
    tile_bytes: int        # bytes avoided if this layer is skipped

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise LayerSkipError("layer name must be a non-empty string")
        object.__setattr__(self, "residual_a",
                           _finite_nonneg(self.residual_a, "residual_a"))
        object.__setattr__(self, "residual_b",
                           _finite_nonneg(self.residual_b, "residual_b"))
        object.__setattr__(self, "lipschitz",
                           _finite_nonneg(self.lipschitz, "lipschitz"))
        if isinstance(self.tile_bytes, bool) or not isinstance(
                self.tile_bytes, int) or self.tile_bytes <= 0:
            raise LayerSkipError("tile_bytes must be a positive int")


@dataclass(frozen=True)
class SkipCertificate:
    skipped: tuple          # indices into the layer list, ascending
    logit_bound: float      # certified max |delta logit_i|
    bytes_saved: int
    bytes_total: int
    epsilon: float
    dense_materialized: int = 0

    def certifies(self, margin) -> bool:
        """True iff observed top1-top2 margin proves argmax unchanged."""
        if isinstance(margin, bool) or not isinstance(margin, (int, float)):
            raise LayerSkipError("margin must be a real number")
        margin = float(margin)
        if not math.isfinite(margin) or margin < 0.0:
            raise LayerSkipError("margin must be finite and >= 0")
        return margin > 2.0 * self.logit_bound


def _validate_layers(layers):
    if not isinstance(layers, (list, tuple)) or not layers:
        raise LayerSkipError("layers must be a non-empty list/tuple")
    names = set()
    for layer in layers:
        if not isinstance(layer, LayerSpec):
            raise LayerSkipError("every layer must be a LayerSpec")
        if layer.name in names:
            raise LayerSkipError(f"duplicate layer name {layer.name!r}")
        names.add(layer.name)
    return tuple(layers)


def _exact_bound(layers, skipped, h_norm, head_row_norm):
    """Sequential perturbation bound for a chosen skip set (see module doc)."""
    e = 0.0
    h_bound = h_norm
    for idx, layer in enumerate(layers):
        if idx in skipped:
            e += layer.residual_a * h_bound + layer.residual_b
        else:
            e *= layer.lipschitz
        h_bound = (1.0 + layer.residual_a) * h_bound + layer.residual_b
        if not (math.isfinite(e) and math.isfinite(h_bound)):
            raise LayerSkipError("bound overflowed; constants too loose")
    return head_row_norm * e


def plan_skip(layers, h_norm, head_row_norm, epsilon, *, enabled=False):
    """Select layers to skip within a certified logit-perturbation budget.

    Greedy by bytes saved per standalone bound cost, then repaired
    against the exact sequential bound (worst-ratio selections dropped
    until the exact bound fits epsilon).  Deterministic.  Returns a
    SkipCertificate; an empty skip set is a valid, honest result.
    """
    if enabled is not True:
        raise LayerSkipError("certified layer skip is opt-in: enabled=True")
    layers = _validate_layers(layers)
    h_norm = _finite_nonneg(h_norm, "h_norm")
    head_row_norm = _finite_nonneg(head_row_norm, "head_row_norm")
    if head_row_norm == 0.0:
        raise LayerSkipError("head_row_norm must be > 0")
    epsilon = _finite_nonneg(epsilon, "epsilon")
    if epsilon == 0.0:
        raise LayerSkipError("epsilon must be > 0")

    # Standalone cost of skipping only layer l (exact for a singleton).
    costs = []
    for idx, layer in enumerate(layers):
        cost = _exact_bound(layers, {idx}, h_norm, head_row_norm)
        ratio = layer.tile_bytes / cost if cost > 0.0 else math.inf
        costs.append((ratio, idx))
    # Best ratio first; tie-break by index for determinism.  Zero-cost
    # (provably identity) layers have infinite ratio and go first.
    order = [idx for _, idx in sorted(costs, key=lambda t: (-t[0], t[1]))]

    selected = set()
    for idx in order:
        trial = selected | {idx}
        if _exact_bound(layers, trial, h_norm, head_row_norm) <= epsilon:
            selected = trial

    bound = _exact_bound(layers, selected, h_norm, head_row_norm)
    return SkipCertificate(
        skipped=tuple(sorted(selected)),
        logit_bound=bound,
        bytes_saved=sum(layers[i].tile_bytes for i in selected),
        bytes_total=sum(layer.tile_bytes for layer in layers),
        epsilon=epsilon,
    )
