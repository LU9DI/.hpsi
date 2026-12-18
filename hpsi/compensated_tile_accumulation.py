"""Opt-in compensated (Neumaier) accumulation of streamed tile partials.

Standalone staging module (stdlib only). Nothing imports this by default;
constructing the accumulator requires ``enabled=True`` exactly.

Motivation: HPSI streams weight tiles and accumulates per-row partial sums
in fp32. Naive fp32 accumulation loses small partials whenever large
partials of opposite sign cancel (catastrophic cancellation across tiles).
Neumaier's improved Kahan summation tracks the rounding error of every
addition in a compensation term, at ~4 fp32 flops per partial instead of 1,
with state of two fp32 vectors (sum + compensation) regardless of how many
tiles stream past. All arithmetic here is simulated in fp32 (each operation
rounded through ``struct``) so behaviour matches an fp32 accumulator; the
error certificate is tracked in float64.

This is exactness hardening, not compression: it stores no weights, saves
no weight bytes, and does not change the model. In well-conditioned regimes
naive fp32 is already accurate and this buys nothing (see benchmark).
"""

from __future__ import annotations

import math
import struct

__all__ = ["CompensatedTileAccumulator", "CompensatedAccumulationError"]

_F32 = struct.Struct("f")
_UNIT_ROUNDOFF = 2.0 ** -24  # fp32 unit roundoff u


class CompensatedAccumulationError(ValueError):
    """Raised fail-closed on any invalid opt-in, input, or overflow."""


def _f32(x: float) -> float:
    return _F32.unpack(_F32.pack(x))[0]


def _validate_vector(values, width: int, what: str) -> list[float]:
    if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
        raise CompensatedAccumulationError(f"{what} must be a sequence of numbers")
    if len(values) != width:
        raise CompensatedAccumulationError(
            f"{what} width {len(values)} != accumulator width {width}"
        )
    out = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CompensatedAccumulationError(f"{what} entries must be real numbers")
        fv = float(v)
        if not math.isfinite(fv):
            raise CompensatedAccumulationError(f"{what} entries must be finite")
        r = _f32(fv)
        if not math.isfinite(r):
            raise CompensatedAccumulationError(f"{what} entry overflows fp32")
        out.append(r)
    return out


class CompensatedTileAccumulator:
    """Neumaier-compensated fp32 accumulator over streamed partial vectors."""

    def __init__(self, width: int, *, enabled: bool = False) -> None:
        if enabled is not True:
            raise CompensatedAccumulationError(
                "opt-in required: pass enabled=True exactly"
            )
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise CompensatedAccumulationError("width must be a positive int")
        self._width = width
        self._sum = [0.0] * width
        self._comp = [0.0] * width
        self._sum_abs = [0.0] * width  # float64, for the error certificate
        self._count = 0
        self._flops = 0

    @property
    def width(self) -> int:
        return self._width

    @property
    def count(self) -> int:
        """Number of partial vectors added (merge counts as 2)."""
        return self._count

    @property
    def flops(self) -> int:
        """Counted fp32 flops (4 per element per add; naive would be 1)."""
        return self._flops

    def _add_validated(self, partials: list[float]) -> None:
        # Compute into fresh lists; commit only if nothing overflows,
        # so a failed add leaves the accumulator untouched (fail-closed).
        new_sum = list(self._sum)
        new_comp = list(self._comp)
        for i, x in enumerate(partials):
            s = new_sum[i]
            t = _f32(s + x)
            if not math.isfinite(t):
                raise CompensatedAccumulationError("fp32 overflow in accumulation")
            if abs(s) >= abs(x):
                err = _f32(_f32(s - t) + x)
            else:
                err = _f32(_f32(x - t) + s)
            c = _f32(new_comp[i] + err)
            if not math.isfinite(c):
                raise CompensatedAccumulationError("fp32 overflow in compensation")
            new_sum[i] = t
            new_comp[i] = c
        self._sum = new_sum
        self._comp = new_comp
        for i, x in enumerate(partials):
            self._sum_abs[i] += abs(x)
        self._count += 1
        self._flops += 4 * self._width

    def add(self, partials) -> None:
        """Add one tile's partial-sum vector (fp32 semantics)."""
        self._add_validated(_validate_vector(partials, self._width, "partials"))

    def merge(self, other: "CompensatedTileAccumulator") -> None:
        """Absorb another accumulator (e.g. a split-KV worker's partials).

        The other's sum and compensation enter as two compensated terms,
        so merging does not discard the other's tracked rounding error.
        """
        if not isinstance(other, CompensatedTileAccumulator):
            raise CompensatedAccumulationError("merge target must be an accumulator")
        if other._width != self._width:
            raise CompensatedAccumulationError("merge width mismatch")
        if other is self:
            raise CompensatedAccumulationError("cannot merge accumulator into itself")
        # Snapshot first: a failure in the second add must not half-merge.
        snapshot = (list(self._sum), list(self._comp), list(self._sum_abs),
                    self._count, self._flops)
        try:
            self._add_validated(list(other._sum))
            self._add_validated(list(other._comp))
        except CompensatedAccumulationError:
            (self._sum, self._comp, self._sum_abs,
             self._count, self._flops) = snapshot
            raise
        for i in range(self._width):
            # The other's own terms also belong in the certificate.
            self._sum_abs[i] += other._sum_abs[i] - abs(other._sum[i]) - abs(other._comp[i])

    def result(self) -> list[float]:
        """Final compensated sums, rounded to fp32."""
        out = []
        for s, c in zip(self._sum, self._comp):
            r = _f32(s + c)
            if not math.isfinite(r):
                raise CompensatedAccumulationError("fp32 overflow in final result")
            out.append(r)
        return out

    def error_bound(self) -> list[float]:
        """Per-element certificate: |result - exact sum of fp32 inputs| <= bound.

        Neumaier bound (2u + O(n u^2)) * sum|x_i|, plus u*|result| for the
        final rounding, with u = 2^-24. The exact sum is over the fp32
        values actually added (inputs are rounded to fp32 on entry).
        """
        n = self._count
        coef = 2.0 * _UNIT_ROUNDOFF + n * _UNIT_ROUNDOFF ** 2
        res = self.result()
        return [coef * sa + _UNIT_ROUNDOFF * abs(r)
                for sa, r in zip(self._sum_abs, res)]

    def state_bytes(self) -> int:
        """Resident accumulator state: sum + compensation, fp32 each."""
        return 2 * self._width * 4

    def reset(self) -> None:
        self._sum = [0.0] * self._width
        self._comp = [0.0] * self._width
        self._sum_abs = [0.0] * self._width
        self._count = 0
        self._flops = 0
