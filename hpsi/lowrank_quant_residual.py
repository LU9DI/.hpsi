"""Opt-in low-rank + quantized-residual weight compression (stdlib only).

Gap this fills: groupwise weight quantization (already in HPSI) spends
the same bits on every entry, including the large low-rank component
real weight matrices carry.  Splitting ``W = L + R`` with ``L`` rank-r
(fp16-modelled factors ``U V^T``) and quantizing only the residual
``R`` lets the residual drop to fewer bits at equal-or-lower total
bytes *when the matrix actually has low-rank structure* -- and the
exact certificate below says, per matrix, whether it did.  When it
does not (full-rank noise), the factor overhead makes this strictly
worse than plain quantization; the benchmark reports that negative
instead of hiding it.

Method (LoftQ-style alternation, simplified):
  1. rank-r approximation of ``W`` by power-iteration deflation
     (deterministic LCG init, no RNG state, no NumPy);
  2. groupwise symmetric quantization of the residual ``W - L``;
  3. optionally refit ``L`` to ``W - Q(R)`` and requantize, keeping
     the candidate with the smallest *exact* Frobenius error (same
     byte plan for every candidate, so selection is honest).

Certificate (exact, computed from the stored entries, not estimated):
  ``E = W - (U V^T + Q)``; ``frobenius_error = ||E||_F`` and per-row
  ``|y_i - yhat_i| <= ||E_i||_2 * ||x||_2`` (Cauchy-Schwarz).

Opt-in and fail-closed: construction requires ``enabled=True``;
invalid geometry/bits/rank/entries raise ``LowRankQuantError`` with no
partial result.  Nothing imports this module yet; defaults elsewhere
are unchanged.  ``matvec`` streams row groups and never builds a
dense dequantized matrix (``dense_materialized = 0``); encoding takes
the caller's dense matrix as input, which is the caller's memory.
No quality/latency claim: Python reference, synthetic evidence only.
"""

from __future__ import annotations

import math
from operator import mul
from dataclasses import dataclass

__all__ = ["LowRankQuantError", "LowRankQuantResidual", "byte_plan"]


class LowRankQuantError(ValueError):
    """Raised on any invalid input; no partial result is produced."""


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_matrix(w) -> tuple[int, int]:
    if not isinstance(w, (list, tuple)) or not w:
        raise LowRankQuantError("matrix must be a non-empty list of rows")
    cols = None
    for row in w:
        if not isinstance(row, (list, tuple)) or not row:
            raise LowRankQuantError("each row must be a non-empty list")
        if cols is None:
            cols = len(row)
        elif len(row) != cols:
            raise LowRankQuantError("ragged matrix")
        for v in row:
            if not _is_num(v):
                raise LowRankQuantError("non-finite or non-numeric entry")
    return len(w), cols


def byte_plan(rows: int, cols: int, rank: int, bits: int, group_size: int) -> dict:
    """Modelled stored bytes (formula only; header 16 B)."""
    for name, v in (("rows", rows), ("cols", cols), ("group_size", group_size)):
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise LowRankQuantError(f"{name} must be a positive int")
    if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
        raise LowRankQuantError("rank must be a non-negative int")
    if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
        raise LowRankQuantError("bits must be an int in 2..8")
    groups_per_row = -(-cols // group_size)
    codes = -(-rows * cols * bits // 8)
    scales = rows * groups_per_row * 2          # fp16 per group
    factors = rank * (rows + cols) * 2          # fp16 U and V
    header = 16
    return {
        "codes_bytes": codes,
        "scales_bytes": scales,
        "factors_bytes": factors,
        "header_bytes": header,
        "total_bytes": codes + scales + factors + header,
        "bits_per_weight": (codes + scales + factors + header) * 8 / (rows * cols),
    }


def _lcg_vector(n: int, seed: int) -> list[float]:
    state = (seed * 2654435761 + 1013904223) & 0xFFFFFFFF
    out = []
    for _ in range(n):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        out.append(state / 0xFFFFFFFF - 0.5)
    norm = math.sqrt(sum(v * v for v in out)) or 1.0
    return [v / norm for v in out]


def _rank_r_approx(w, rows, cols, rank, iterations):
    """Power-iteration deflation. Returns (U, V) with L = U V^T, U rows x rank."""
    residual = [list(map(float, row)) for row in w]
    u_cols, v_cols = [], []
    for comp in range(rank):
        v = _lcg_vector(cols, seed=comp + 1)
        cols_t = list(zip(*residual))
        sigma = 0.0
        u = [0.0] * rows
        for _ in range(iterations):
            u = [sum(map(mul, row, v)) for row in residual]
            sigma = math.sqrt(sum(t * t for t in u))
            if sigma == 0.0:
                break
            u = [t / sigma for t in u]
            v_new = [sum(map(mul, col, u)) for col in cols_t]
            nv = math.sqrt(sum(t * t for t in v_new))
            if nv == 0.0:
                sigma = 0.0
                break
            v_new = [t / nv for t in v_new]
            delta = max(abs(a - b) for a, b in zip(v_new, v))
            v, sigma = v_new, nv
            if delta < 1e-12:
                break
        if sigma == 0.0:
            break  # residual exhausted; effective rank < requested
        u_cols.append([sigma * t for t in u])   # fold sigma into U
        v_cols.append(v)
        for i in range(rows):
            ui = u_cols[-1][i]
            residual[i] = [rv - ui * vj for rv, vj in zip(residual[i], v)]
    eff = len(u_cols)
    U = [[u_cols[k][i] for k in range(eff)] for i in range(rows)]
    V = [[v_cols[k][j] for k in range(eff)] for j in range(cols)]
    return U, V


def _quantize_residual(residual, rows, cols, bits, group_size):
    qmax = (1 << (bits - 1)) - 1
    codes, scales = [], []
    for i in range(rows):
        row_codes, row_scales = [], []
        for g0 in range(0, cols, group_size):
            g1 = min(cols, g0 + group_size)
            peak = max(abs(residual[i][j]) for j in range(g0, g1))
            scale = peak / qmax if peak > 0 else 1.0
            row_scales.append(scale)
            for j in range(g0, g1):
                c = int(round(residual[i][j] / scale))
                row_codes.append(max(-qmax - 1, min(qmax, c)))
        codes.append(row_codes)
        scales.append(row_scales)
    return codes, scales


def _dequant(codes, scales, i, j, group_size):
    return codes[i][j] * scales[i][j // group_size]


def _exact_error(w, U, V, codes, scales, rows, cols, group_size):
    eff = len(U[0]) if rows else 0
    total, row_norms = 0.0, []
    for i in range(rows):
        acc = 0.0
        for j in range(cols):
            approx = _dequant(codes, scales, i, j, group_size)
            if eff:
                approx += sum(U[i][k] * V[j][k] for k in range(eff))
            d = w[i][j] - approx
            acc += d * d
        row_norms.append(math.sqrt(acc))
        total += acc
    return math.sqrt(total), row_norms


@dataclass(frozen=True)
class LowRankQuantResidual:
    rows: int
    cols: int
    rank: int            # effective rank actually stored
    bits: int
    group_size: int
    U: tuple             # rows x rank
    V: tuple             # cols x rank
    codes: tuple         # rows x cols ints in [-(2^(b-1)), 2^(b-1)-1]
    scales: tuple        # rows x groups positive floats
    frobenius_error: float
    row_error_norms: tuple
    dense_materialized: int = 0

    @classmethod
    def encode(cls, w, *, enabled=False, rank=8, bits=3, group_size=64,
               alternations=1, iterations=60):
        if enabled is not True:
            raise LowRankQuantError("opt-in required: pass enabled=True")
        rows, cols = _validate_matrix(w)
        if not isinstance(rank, int) or isinstance(rank, bool) or not 0 <= rank < min(rows, cols):
            raise LowRankQuantError("rank must be an int in [0, min(rows, cols))")
        if not isinstance(bits, int) or isinstance(bits, bool) or not 2 <= bits <= 8:
            raise LowRankQuantError("bits must be an int in 2..8")
        if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
            raise LowRankQuantError("group_size must be a positive int")
        if not isinstance(alternations, int) or isinstance(alternations, bool) or not 0 <= alternations <= 4:
            raise LowRankQuantError("alternations must be an int in 0..4")
        if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations <= 0:
            raise LowRankQuantError("iterations must be a positive int")
        w = [[float(v) for v in row] for row in w]

        best = None
        target = w
        for _round in range(alternations + 1):
            U, V = _rank_r_approx(target, rows, cols, rank, iterations)
            eff = len(U[0]) if U else 0
            residual = [
                [w[i][j] - (sum(U[i][k] * V[j][k] for k in range(eff)) if eff else 0.0)
                 for j in range(cols)]
                for i in range(rows)
            ]
            codes, scales = _quantize_residual(residual, rows, cols, bits, group_size)
            frob, row_norms = _exact_error(w, U, V, codes, scales, rows, cols, group_size)
            if best is None or frob < best[0]:
                best = (frob, row_norms, U, V, codes, scales)
            # Next round: refit low-rank part to what quantization missed.
            target = [
                [w[i][j] - _dequant(codes, scales, i, j, group_size) for j in range(cols)]
                for i in range(rows)
            ]
        frob, row_norms, U, V, codes, scales = best
        return cls(
            rows=rows, cols=cols, rank=len(U[0]) if U else 0, bits=bits,
            group_size=group_size,
            U=tuple(tuple(r) for r in U), V=tuple(tuple(r) for r in V),
            codes=tuple(tuple(r) for r in codes),
            scales=tuple(tuple(r) for r in scales),
            frobenius_error=frob, row_error_norms=tuple(row_norms),
        )

    def byte_plan(self) -> dict:
        return byte_plan(self.rows, self.cols, self.rank, self.bits, self.group_size)

    def matvec(self, x) -> list[float]:
        if not isinstance(x, (list, tuple)) or len(x) != self.cols:
            raise LowRankQuantError("x length must equal cols")
        if any(not _is_num(v) for v in x):
            raise LowRankQuantError("x entries must be finite numbers")
        # Low-rank part: t = V^T x (rank-vector), then U t per row.
        t = [sum(self.V[j][k] * x[j] for j in range(self.cols)) for k in range(self.rank)]
        out = []
        for i in range(self.rows):
            acc = sum(self.U[i][k] * t[k] for k in range(self.rank))
            for g0 in range(0, self.cols, self.group_size):
                scale = self.scales[i][g0 // self.group_size]
                g1 = min(self.cols, g0 + self.group_size)
                acc += scale * sum(self.codes[i][j] * x[j] for j in range(g0, g1))
            out.append(acc)
        return out

    def row_error_bounds(self, x) -> list[float]:
        """Exact per-row bound |y_i - yhat_i| <= ||E_i|| * ||x||."""
        if not isinstance(x, (list, tuple)) or len(x) != self.cols or any(not _is_num(v) for v in x):
            raise LowRankQuantError("x must be finite numbers of length cols")
        nx = math.sqrt(sum(float(v) * float(v) for v in x))
        return [n * nx for n in self.row_error_norms]

    def to_entries(self) -> dict:
        return {
            "rows": self.rows, "cols": self.cols, "rank": self.rank,
            "bits": self.bits, "group_size": self.group_size,
            "U": [list(r) for r in self.U], "V": [list(r) for r in self.V],
            "codes": [list(r) for r in self.codes],
            "scales": [list(r) for r in self.scales],
        }

    @classmethod
    def from_entries(cls, entries, w=None):
        """Rebuild from stored entries, fail-closed on any corruption.

        If the original ``w`` is supplied the exact certificate is
        recomputed; otherwise error fields are ``inf``/``inf`` rows --
        an unverified container must never claim a bound.
        """
        if not isinstance(entries, dict):
            raise LowRankQuantError("entries must be a dict")
        try:
            rows, cols = entries["rows"], entries["cols"]
            rank, bits, group_size = entries["rank"], entries["bits"], entries["group_size"]
            U, V, codes, scales = entries["U"], entries["V"], entries["codes"], entries["scales"]
        except KeyError as exc:
            raise LowRankQuantError(f"missing entry {exc}") from exc
        byte_plan(rows, cols, rank, bits, group_size)  # validates scalars
        if rank >= min(rows, cols) and rank != 0:
            raise LowRankQuantError("rank out of range")
        groups = -(-cols // group_size)
        qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1

        def check(mat, n_rows, n_cols, kind):
            if not isinstance(mat, (list, tuple)) or len(mat) != n_rows:
                raise LowRankQuantError(f"{kind} row count mismatch")
            for row in mat:
                if not isinstance(row, (list, tuple)) or len(row) != n_cols:
                    raise LowRankQuantError(f"{kind} shape mismatch")
                for v in row:
                    if kind == "codes":
                        if not isinstance(v, int) or isinstance(v, bool) or not qmin <= v <= qmax:
                            raise LowRankQuantError("code out of range")
                    elif kind == "scales":
                        if not _is_num(v) or v <= 0:
                            raise LowRankQuantError("scale must be positive finite")
                    elif not _is_num(v):
                        raise LowRankQuantError(f"{kind} entry not finite")

        check(U, rows, rank, "U")
        check(V, cols, rank, "V")
        check(codes, rows, cols, "codes")
        check(scales, rows, groups, "scales")
        if w is not None:
            if _validate_matrix(w) != (rows, cols):
                raise LowRankQuantError("w shape mismatch")
            frob, row_norms = _exact_error(
                [[float(v) for v in r] for r in w], U, V, codes, scales,
                rows, cols, group_size)
        else:
            frob, row_norms = math.inf, [math.inf] * rows
        return cls(rows=rows, cols=cols, rank=rank, bits=bits, group_size=group_size,
                   U=tuple(tuple(float(v) for v in r) for r in U),
                   V=tuple(tuple(float(v) for v in r) for r in V),
                   codes=tuple(tuple(r) for r in codes),
                   scales=tuple(tuple(float(v) for v in r) for r in scales),
                   frobenius_error=frob, row_error_norms=tuple(row_norms))
