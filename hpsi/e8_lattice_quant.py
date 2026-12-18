"""Opt-in E8 lattice vector quantization (shadow, stdlib only).

QuIP#-style idea, reduced to its exact geometric core: quantize groups
of 8 weights to the nearest point of the E8 lattice (scaled by a
declared ``scale``) instead of rounding each weight independently to
the cubic lattice Z^8.  E8 is unimodular (covolume 1, same point
density as Z^8 at the same scale) but packs spheres better, so its
quantization MSE at the same density is lower in theory (normalized
second moment ~0.0717 vs 1/12 ~ 0.0833 for the cube).

This module is ONLY the exact nearest-point quantizer plus a scalar
baseline at the same scale.  It does not run a model, move weights,
entropy-code anything, or claim quality/PPL: a fixed-length encoding
of lattice coordinates can cost MORE bits than scalar codes at the
same scale, so any real rate win depends on entropy coding (already
in main: rANS/Huffman) and on evaluation on real weights -- both
gated, out of scope here.  Nothing imports this module by default;
``enabled=True`` (exact bool) is required.

E8 = {x in R^8 : all coords integer or all half-integer, sum even}.
Points are returned doubled (``points2`` = 2*point, exact ints):
all even or all odd, sum divisible by 4.
"""
from __future__ import annotations

import math

__all__ = ["E8Error", "quantize_e8_groups", "decode_points2", "verify_entry"]

_MAX_GROUPS = 4096
_DIM = 8
_ENTRY_KEYS = {
    "kind", "shadow", "downloaded_bytes", "scale", "max_coord",
    "n_groups", "points2", "mse_e8", "mse_scalar_same_scale",
    "mse_ratio_e8_over_scalar",
}


class E8Error(ValueError):
    """Raised fail-closed on any invalid input or tampered entry."""


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def _validate(groups, scale, max_coord, enabled):
    if enabled is not True:
        raise E8Error("opt-in required: enabled=True (exact bool)")
    if not _is_num(scale) or not (0 < scale <= 1024):
        raise E8Error("scale must be a finite number in (0, 1024]")
    if not _is_num(max_coord) or not (0 < max_coord <= 4096):
        raise E8Error("max_coord must be a finite number in (0, 4096]")
    if not isinstance(groups, list) or not groups:
        raise E8Error("groups must be a non-empty list")
    if len(groups) > _MAX_GROUPS:
        raise E8Error(f"too many groups (>{_MAX_GROUPS})")
    parsed = []
    for g in groups:
        if not isinstance(g, list) or len(g) != _DIM:
            raise E8Error(f"each group must be a list of {_DIM} numbers")
        if not all(_is_num(v) for v in g):
            raise E8Error("group values must be finite numbers (bool rejected)")
        parsed.append([float(v) for v in g])
    return parsed, float(scale), float(max_coord)


def _round_half_up(y: float) -> int:
    return math.floor(y + 0.5)


def _nearest_d8(y):
    """Nearest integer vector with even coordinate sum (ties: lowest
    index, then +1 direction -- deterministic)."""
    r = [_round_half_up(v) for v in y]
    if sum(r) % 2 == 0:
        return r
    best = None  # (extra_cost, index, delta)
    for i in range(_DIM):
        for delta in (1, -1):
            cand = r[i] + delta
            extra = (cand - y[i]) ** 2 - (r[i] - y[i]) ** 2
            key = (extra, i, -delta)
            if best is None or key < best[0]:
                best = (key, i, delta)
    _, i, delta = best
    r[i] += delta
    return r


def _nearest_e8(y):
    """Nearest E8 point to y (unit scale). Tie prefers integer point."""
    d8 = _nearest_d8(y)
    half = [v + 0.5 for v in _nearest_d8([v - 0.5 for v in y])]
    err_d8 = sum((a - b) ** 2 for a, b in zip(d8, y))
    err_half = sum((a - b) ** 2 for a, b in zip(half, y))
    return half if err_half < err_d8 else [float(v) for v in d8]


def quantize_e8_groups(groups, scale, max_coord, enabled=False):
    """Quantize each 8-group to scaled E8; fail-closed, no clipping.

    Raises E8Error if any nearest lattice coordinate exceeds
    ``max_coord`` in magnitude (declared range; outliers are refused,
    never silently clipped).  Also reports scalar Z^8 rounding MSE at
    the SAME scale (same lattice density) as the baseline.
    """
    parsed, scale, max_coord = _validate(groups, scale, max_coord, enabled)
    points2, sse_e8, sse_scalar = [], 0.0, 0.0
    for g in parsed:
        y = [v / scale for v in g]
        p = _nearest_e8(y)
        if any(abs(c) * scale > max_coord for c in p):
            raise E8Error(
                "nearest E8 coordinate exceeds declared max_coord; "
                "refusing instead of clipping (fail-closed)")
        points2.append([int(round(2 * c)) for c in p])
        sse_e8 += sum((c * scale - v) ** 2 for c, v in zip(p, g))
        sse_scalar += sum(((_round_half_up(v) - v) * scale) ** 2
                           for v in y)
    n = len(parsed) * _DIM
    mse_e8, mse_scalar = sse_e8 / n, sse_scalar / n
    return {
        "kind": "e8_lattice_quant_shadow",
        "shadow": True,
        "downloaded_bytes": 0,
        "scale": scale,
        "max_coord": max_coord,
        "n_groups": len(parsed),
        "points2": points2,
        "mse_e8": mse_e8,
        "mse_scalar_same_scale": mse_scalar,
        "mse_ratio_e8_over_scalar": (
            mse_e8 / mse_scalar if mse_scalar > 0 else None),
    }


def decode_points2(points2, scale, enabled=False):
    """Validate exact E8 membership and decode doubled points."""
    if enabled is not True:
        raise E8Error("opt-in required: enabled=True (exact bool)")
    if not _is_num(scale) or not (0 < scale <= 1024):
        raise E8Error("scale must be a finite number in (0, 1024]")
    if not isinstance(points2, list) or not points2 \
            or len(points2) > _MAX_GROUPS:
        raise E8Error(f"points2 must be a list of 1..{_MAX_GROUPS} points")
    out = []
    for p in points2:
        if not isinstance(p, list) or len(p) != _DIM or not all(
                isinstance(c, int) and not isinstance(c, bool) for c in p):
            raise E8Error("each point must be 8 exact ints (doubled coords)")
        parities = {c % 2 for c in p}
        if len(parities) != 1 or sum(p) % 4 != 0:
            raise E8Error("point is not in E8 (parity/sum rule violated)")
        out.append([c / 2.0 * float(scale) for c in p])
    return out


def verify_entry(entry, groups, enabled=False):
    """Recompute from declared inputs; any tampering -> E8Error."""
    if enabled is not True:
        raise E8Error("opt-in required: enabled=True (exact bool)")
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        raise E8Error(f"entry keys must be exactly {sorted(_ENTRY_KEYS)}")
    if entry["kind"] != "e8_lattice_quant_shadow" \
            or entry["shadow"] is not True \
            or entry["downloaded_bytes"] != 0:
        raise E8Error("entry kind/shadow/downloaded_bytes tampered")
    fresh = quantize_e8_groups(groups, entry["scale"], entry["max_coord"],
                               enabled=True)
    if fresh["points2"] != entry["points2"] \
            or fresh["n_groups"] != entry["n_groups"]:
        raise E8Error("entry points diverge from recomputation")
    for k in ("mse_e8", "mse_scalar_same_scale"):
        if not _is_num(entry[k]) or abs(entry[k] - fresh[k]) > 1e-12:
            raise E8Error(f"entry {k} diverges from recomputation")
    r, fr = entry["mse_ratio_e8_over_scalar"], \
        fresh["mse_ratio_e8_over_scalar"]
    if (r is None) != (fr is None) or (
            r is not None and (not _is_num(r) or abs(r - fr) > 1e-12)):
        raise E8Error("entry mse ratio diverges from recomputation")
    return True
