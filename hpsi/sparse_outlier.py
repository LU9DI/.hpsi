"""Opt-in sparse-outlier weight codec (SpQR-style), standalone staging.

Bulk weights are group-wise symmetric int4; entries whose
sensitivity-weighted quantization error exceeds a caller tolerance are
extracted and stored exact (fp16-modelled). The residual certificate is
computed exactly at encode time, so the stored error is known, not
estimated. Fail-closed: without strict opt-in, on invalid input, or when
the outlier budget cannot meet the tolerance (and exact fallback is off),
it raises and returns no partial result. Nothing imports this module;
the default path is unchanged. Stdlib only; no weights are downloaded.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class SparseOutlierError(ValueError):
    pass


def _num(v, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise SparseOutlierError(f"{what} must be a real number")
    f = float(v)
    if not math.isfinite(f):
        raise SparseOutlierError(f"{what} must be finite")
    return f


@dataclass(frozen=True)
class Entry:
    mode: str  # "sparse_outlier" | "exact_fallback"
    n: int
    group_size: int
    codes: tuple  # int in [-8, 7], empty on exact fallback
    scales: tuple  # per-group fp16-modelled scale
    outliers: tuple  # ((index, exact_value), ...) sorted by index
    exact_values: tuple  # only on exact fallback
    residual_l2: float  # exact ||w - decode(entry)||
    max_abs_error: float
    max_weighted_error: float  # max_i sensitivity_i * |error_i|

    @property
    def outlier_count(self):
        return len(self.outliers)

    def modelled_bytes(self):
        """Labelled byte model: int4 codes packed 2/byte, fp16 scales and
        outlier values, index 2 B if n < 65536 else 4 B, 16 B header."""
        if self.mode == "exact_fallback":
            return 16 + 2 * self.n
        idx = 2 if self.n < 65536 else 4
        return (16 + (self.n + 1) // 2 + 2 * len(self.scales)
                + self.outlier_count * (2 + idx))


class SparseOutlierCodec:
    def __init__(self, *, enabled=False, group_size=64,
                 max_weighted_error=None, max_outlier_fraction=0.02,
                 outlier_ratio=8.0, allow_exact_fallback=False):
        if enabled is not True:
            raise SparseOutlierError("opt-in required: enabled=True")
        if isinstance(group_size, bool) or not isinstance(group_size, int) \
                or group_size <= 0:
            raise SparseOutlierError("group_size must be a positive int")
        tol = _num(max_weighted_error, "max_weighted_error")
        if tol <= 0:
            raise SparseOutlierError("max_weighted_error must be > 0")
        frac = _num(max_outlier_fraction, "max_outlier_fraction")
        if not (0.0 <= frac <= 0.25):
            raise SparseOutlierError("max_outlier_fraction must be in [0, 0.25]")
        ratio = _num(outlier_ratio, "outlier_ratio")
        if ratio <= 1:
            raise SparseOutlierError("outlier_ratio must be > 1")
        self.outlier_ratio = ratio
        if not isinstance(allow_exact_fallback, bool):
            raise SparseOutlierError("allow_exact_fallback must be bool")
        self.group_size = group_size
        self.tol = tol
        self.max_outlier_fraction = frac
        self.allow_exact_fallback = allow_exact_fallback

    def encode(self, weights, sensitivities):
        if not isinstance(weights, (list, tuple)) or not weights:
            raise SparseOutlierError("weights must be a non-empty list/tuple")
        if not isinstance(sensitivities, (list, tuple)) \
                or len(sensitivities) != len(weights):
            raise SparseOutlierError("sensitivities must match weights length")
        w = [_num(v, "weight") for v in weights]
        s = [_num(v, "sensitivity") for v in sensitivities]
        if any(v < 0 for v in s):
            raise SparseOutlierError("sensitivities must be >= 0")
        n, g = len(w), self.group_size
        # Phase 1: magnitude outliers contaminate the group scale (the
        # large weight itself quantizes well; its small neighbours are
        # the victims), so extract them before computing scales.
        extracted = set()
        for start in range(0, n, g):
            mags = sorted(abs(v) for v in w[start:start + g])
            med = mags[len(mags) // 2] if len(mags) % 2 else \
                0.5 * (mags[len(mags) // 2 - 1] + mags[len(mags) // 2])
            for i in range(start, min(start + g, n)):
                if (med == 0 and w[i] != 0) or \
                        (med > 0 and abs(w[i]) > self.outlier_ratio * med):
                    extracted.add(i)
        scales, codes = [], [0] * n
        for start in range(0, n, g):
            kept = [abs(w[i]) for i in range(start, min(start + g, n))
                    if i not in extracted]
            peak = max(kept) if kept else 0.0
            scale = peak / 7.0 if peak > 0 else 1.0
            scales.append(scale)
            for i in range(start, min(start + g, n)):
                codes[i] = max(-8, min(7, int(round(w[i] / scale))))
        # Phase 2: remaining sensitivity-weighted violators are extracted
        # exact too; if the total exceeds budget, fail closed / fallback.
        errors = [abs(w[i] - codes[i] * scales[i // g]) for i in range(n)]
        needed = sorted(extracted | {i for i in range(n)
                                     if s[i] * errors[i] > self.tol})
        budget = int(self.max_outlier_fraction * n)
        if len(needed) > budget:
            if not self.allow_exact_fallback:
                raise SparseOutlierError(
                    f"tolerance needs {len(needed)} outliers > budget {budget}; "
                    "refusing partial result")
            return Entry("exact_fallback", n, g, (), (), (), tuple(w),
                         0.0, 0.0, 0.0)
        outlier_idx = set(needed)
        resid = [0.0 if i in outlier_idx else w[i] - codes[i] * scales[i // g]
                 for i in range(n)]
        return Entry(
            "sparse_outlier", n, g, tuple(codes), tuple(scales),
            tuple((i, w[i]) for i in needed), (),
            math.sqrt(sum(r * r for r in resid)),
            max((abs(r) for r in resid), default=0.0),
            max((s[i] * abs(resid[i]) for i in range(n)), default=0.0))

    @staticmethod
    def decode(entry):
        if not isinstance(entry, Entry):
            raise SparseOutlierError("entry must be an Entry")
        if entry.mode == "exact_fallback":
            return list(entry.exact_values)
        if entry.mode != "sparse_outlier" or len(entry.codes) != entry.n:
            raise SparseOutlierError("corrupt entry")
        out = [entry.codes[i] * entry.scales[i // entry.group_size]
               for i in range(entry.n)]
        for i, v in entry.outliers:
            if not (0 <= i < entry.n):
                raise SparseOutlierError("outlier index out of range")
            out[i] = v
        return out

    @staticmethod
    def matvec_error_bound(entry, x_norm):
        """|(w - decode) . x| <= residual_l2 * ||x||  (Cauchy-Schwarz)."""
        if not isinstance(entry, Entry):
            raise SparseOutlierError("entry must be an Entry")
        xn = _num(x_norm, "x_norm")
        if xn < 0:
            raise SparseOutlierError("x_norm must be >= 0")
        return entry.residual_l2 * xn
