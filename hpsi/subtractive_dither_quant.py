"""Opt-in subtractive-dither scalar quantization (shadow, stdlib only).

Idea: before rounding each weight to a uniform grid, add a deterministic
pseudo-random dither ``d_i`` in ``[-step/2, step/2)`` derived from a shared
seed and the position ``i``; the decoder regenerates the same ``d_i`` and
subtracts it: ``xhat_i = code_i * step - d_i``.

Classical result (no overload): the error ``xhat_i - x_i`` is uniform on
``[-step/2, step/2]`` and statistically independent of ``x_i``, with mean 0
and variance ``step**2 / 12`` -- even for a constant signal inside the
baseline quantizer's dead zone (``|x| < step/2``), which the plain rounding
baseline maps to exactly 0 (100% bias).  The dithered reconstruction is
unbiased in expectation for such small signals.

Honest costs, by construction: MSE is *not* reduced versus the same-step
baseline for busy signals (both ~``step**2/12``), it is much worse for
grid-aligned or tiny inputs (baseline MSE 0 / tiny, dithered MSE
``step**2/12``), the guaranteed no-overload range shrinks by ``step/2`` on
each side, and the decoder must share the exact seed/step/bits metadata.
Nothing here measures model quality; no weights are downloaded or touched.

Strictly opt-in (``enabled=True`` exactly; ``1`` is rejected) and
fail-closed: any invalid input raises :class:`DitherQuantError` and no
partial output is produced.  Overload (code outside the declared bit
width) is refused, never clipped.  Nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "DitherQuantError",
    "DitherEntry",
    "dither_value",
    "encode",
    "decode",
    "baseline_roundtrip",
    "verify_entry",
]

_MASK64 = (1 << 64) - 1
_MAX_N = 8192
_KIND = "subtractive_dither_quant_shadow"


class DitherQuantError(ValueError):
    """Raised for any invalid input; encoding/decoding fails closed."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise DitherQuantError("opt-in required: enabled must be exactly True")


def _validate_params(step: object, bits: object, seed: object) -> None:
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise DitherQuantError("step must be a real number")
    if not math.isfinite(step) or not (0.0 < float(step) <= 1.0):
        raise DitherQuantError("step must be finite and in (0, 1]")
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise DitherQuantError("bits must be an int")
    if not (2 <= bits <= 8):
        raise DitherQuantError("bits must be in [2, 8]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DitherQuantError("seed must be an int")
    if not (0 <= seed < (1 << 63)):
        raise DitherQuantError("seed must be in [0, 2**63)")


def _validate_values(values: object) -> list[float]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise DitherQuantError("values must be an iterable of real numbers")
    vals = list(values)  # type: ignore[arg-type]
    if not (1 <= len(vals) <= _MAX_N):
        raise DitherQuantError(f"values length must be in [1, {_MAX_N}]")
    out: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise DitherQuantError("each value must be a real number")
        fv = float(v)
        if not math.isfinite(fv):
            raise DitherQuantError("each value must be finite")
        out.append(fv)
    return out


def _splitmix64(x: int) -> int:
    """Deterministic 64-bit mix (not cryptographic); stable across runs."""
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def dither_value(seed: int, index: int, step: float) -> float:
    """Dither for position ``index``: uniform in ``[-step/2, step/2)``."""
    _validate_params(step, 8, seed)
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise DitherQuantError("index must be a non-negative int")
    h = _splitmix64((seed & _MASK64) ^ _splitmix64(index))
    unit = (h >> 11) / float(1 << 53)  # [0, 1) with 53-bit resolution
    return (unit - 0.5) * float(step)


@dataclass(frozen=True)
class DitherEntry:
    kind: str
    shadow: bool
    downloaded_bytes: int
    bits: int
    step: float
    seed: int
    codes: tuple[int, ...]
    mse: float
    baseline_mse: float
    mean_error: float
    max_abs_error: float


def _code_range(bits: int) -> tuple[int, int]:
    return (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)


def _round_half_up(y: float) -> int:
    return math.floor(y + 0.5)


def baseline_roundtrip(
    values, *, step: float, bits: int, enabled: bool = False
) -> tuple[list[int], list[float]]:
    """Plain uniform rounding at the same step/bits (no dither)."""
    _require_enabled(enabled)
    _validate_params(step, bits, 0)
    vals = _validate_values(values)
    lo, hi = _code_range(bits)
    codes: list[int] = []
    recon: list[float] = []
    for v in vals:
        c = _round_half_up(v / float(step))
        if not (lo <= c <= hi):
            raise DitherQuantError("baseline overload: code out of range")
        codes.append(c)
        recon.append(c * float(step))
    return codes, recon


def encode(
    values, *, step: float, bits: int, seed: int, enabled: bool = False
) -> DitherEntry:
    """Encode with subtractive dither; refuse overload, never clip."""
    _require_enabled(enabled)
    _validate_params(step, bits, seed)
    vals = _validate_values(values)
    lo, hi = _code_range(bits)
    codes: list[int] = []
    for i, v in enumerate(vals):
        d = dither_value(seed, i, step)
        c = _round_half_up((v + d) / float(step))
        if not (lo <= c <= hi):
            raise DitherQuantError(
                "overload: dithered code out of declared range (refused, "
                "not clipped); guaranteed-safe range shrinks by step/2"
            )
        codes.append(c)
    recon = decode(codes, step=step, bits=bits, seed=seed, enabled=True)
    _, base_recon = baseline_roundtrip(vals, step=step, bits=bits, enabled=True)
    n = len(vals)
    errors = [r - v for r, v in zip(recon, vals)]
    mse = sum(e * e for e in errors) / n
    baseline_mse = sum((r - v) ** 2 for r, v in zip(base_recon, vals)) / n
    return DitherEntry(
        kind=_KIND,
        shadow=True,
        downloaded_bytes=0,
        bits=bits,
        step=float(step),
        seed=seed,
        codes=tuple(codes),
        mse=mse,
        baseline_mse=baseline_mse,
        mean_error=sum(errors) / n,
        max_abs_error=max(abs(e) for e in errors),
    )


def decode(
    codes, *, step: float, bits: int, seed: int, enabled: bool = False
) -> list[float]:
    """Decode by regenerating and subtracting the shared-seed dither."""
    _require_enabled(enabled)
    _validate_params(step, bits, seed)
    if isinstance(codes, (str, bytes)) or not hasattr(codes, "__iter__"):
        raise DitherQuantError("codes must be an iterable of ints")
    code_list = list(codes)  # type: ignore[arg-type]
    if not (1 <= len(code_list) <= _MAX_N):
        raise DitherQuantError(f"codes length must be in [1, {_MAX_N}]")
    lo, hi = _code_range(bits)
    out: list[float] = []
    for i, c in enumerate(code_list):
        if isinstance(c, bool) or not isinstance(c, int):
            raise DitherQuantError("each code must be an int")
        if not (lo <= c <= hi):
            raise DitherQuantError("code out of declared range")
        out.append(c * float(step) - dither_value(seed, i, step))
    return out


def verify_entry(entry: DitherEntry, values, *, enabled: bool = False) -> bool:
    """Recompute from ``values`` and compare every field exactly."""
    _require_enabled(enabled)
    if not isinstance(entry, DitherEntry):
        raise DitherQuantError("entry must be a DitherEntry")
    if entry.kind != _KIND or entry.shadow is not True:
        raise DitherQuantError("entry kind/shadow mismatch")
    if entry.downloaded_bytes != 0:
        raise DitherQuantError("downloaded_bytes must be 0")
    fresh = encode(
        values, step=entry.step, bits=entry.bits, seed=entry.seed, enabled=True
    )
    if fresh != entry:
        raise DitherQuantError("entry does not match recomputation")
    return True
