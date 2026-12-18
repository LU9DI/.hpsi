"""Opt-in Tucker factorization planner for a stack of weight matrices.

A 3-D weight tensor ``T`` of shape ``(d1, d2, d3)`` -- e.g. a stack of
``d3`` expert/head matrices of shape ``(d1, d2)``, or grouped QKV slices --
is approximated as

    T[i, j, k] ~= sum_{a,b,c} core[a, b, c] * U1[i, a] * U2[j, b] * U3[k, c]

with orthonormal factor columns ``U1 (d1 x r1)``, ``U2 (d2 x r2)``,
``U3 (d3 x r3)`` and a small dense ``core (r1 x r2 x r3)``.  Storage is
``r1*r2*r3 + d1*r1 + d2*r2 + d3*r3`` values instead of ``d1*d2*d3``.

The factors come from HOSVD: for each mode, the leading eigenvectors of
the Gram matrix of that mode's unfolding (cyclic Jacobi eigensolver,
stdlib only).  Because the factor columns are nested (rank ``r`` uses the
first ``r`` columns), the core of every rank triple is a sub-tensor of the
full-rank core, and -- the factors being orthonormal -- the exact squared
Frobenius error of a triple is ``||T||^2 - ||core[:r1, :r2, :r3]||^2``.
A 3-D prefix sum over squared full-core entries therefore prices every
rank triple exactly in O(1).  The planner walks triples from cheapest
storage upward, refuses if none meets the declared target with strictly
smaller storage than dense (header charged), and finally recomputes the
error by explicit reconstruction as a certificate -- the reported error
is the recomputed one, not the prefix-sum estimate.

``slice_matvec`` applies one slice ``T[:, :, k]`` to a vector by
contracting ``U2``, then the core against ``U3[k]``, then ``U1``; the
dense slice is never materialized.  ``reconstruct`` exists only for the
planner/test/certificate path and is labelled as such.

This is a standalone staging module: nothing imports it, every public
function requires ``enabled=True`` exactly, and all validation is
fail-closed.  With error > 0 the factorized tensor is *not* the same
model; whether real weight stacks are near-Tucker at useful ranks is an
empirical question this module does not answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

HEADER_BYTES = 16
MAX_DIM = 32
MAX_ELEMENTS = 16384
_NUMERIC_FLOOR = 1e-12  # declared relative floor for target == 0


class TuckerRefused(ValueError):
    """Raised when no rank triple meets the declared target/storage."""


@dataclass(frozen=True)
class TuckerPlan:
    shape: tuple[int, int, int]
    ranks: tuple[int, int, int]
    core: tuple  # nested tuples, shape ranks
    u1: tuple  # d1 x r1
    u2: tuple  # d2 x r2
    u3: tuple  # d3 x r3
    rel_error: float  # exact, recomputed by reconstruction
    stored_bytes: int
    dense_bytes: int
    bytes_per_value: int


def _require_enabled(enabled) -> None:
    if enabled is not True:
        raise ValueError("tucker factorization is opt-in: pass enabled=True")


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_tensor(tensor) -> tuple[int, int, int]:
    if not isinstance(tensor, (list, tuple)) or not tensor:
        raise ValueError("tensor must be a non-empty 3-D nested sequence")
    d1 = len(tensor)
    if not isinstance(tensor[0], (list, tuple)) or not tensor[0]:
        raise ValueError("tensor must be 3-D")
    d2 = len(tensor[0])
    if not isinstance(tensor[0][0], (list, tuple)) or not tensor[0][0]:
        raise ValueError("tensor must be 3-D")
    d3 = len(tensor[0][0])
    for dim in (d1, d2, d3):
        if dim < 2 or dim > MAX_DIM:
            raise ValueError(f"each dimension must be in [2, {MAX_DIM}], got {dim}")
    if d1 * d2 * d3 > MAX_ELEMENTS:
        raise ValueError(f"tensor exceeds {MAX_ELEMENTS} elements")
    for plane in tensor:
        if not isinstance(plane, (list, tuple)) or len(plane) != d2:
            raise ValueError("ragged tensor")
        for row in plane:
            if not isinstance(row, (list, tuple)) or len(row) != d3:
                raise ValueError("ragged tensor")
            for v in row:
                if not _is_number(v):
                    raise ValueError("tensor entries must be finite numbers (no bool/NaN/inf)")
    return d1, d2, d3


def _validate_plan(plan) -> None:
    if not isinstance(plan, TuckerPlan):
        raise ValueError("plan must be a TuckerPlan")
    d1, d2, d3 = plan.shape
    r1, r2, r3 = plan.ranks
    if not (1 <= r1 <= d1 and 1 <= r2 <= d2 and 1 <= r3 <= d3):
        raise ValueError("plan ranks out of range")
    if len(plan.core) != r1 or any(len(p) != r2 for p in plan.core) or \
            any(len(row) != r3 for p in plan.core for row in p):
        raise ValueError("plan core shape mismatch")
    for u, d, r in ((plan.u1, d1, r1), (plan.u2, d2, r2), (plan.u3, d3, r3)):
        if len(u) != d or any(len(row) != r for row in u):
            raise ValueError("plan factor shape mismatch")
    values = [v for p in plan.core for row in p for v in row]
    values += [v for u in (plan.u1, plan.u2, plan.u3) for row in u for v in row]
    if not all(_is_number(v) for v in values):
        raise ValueError("plan entries must be finite numbers")


def _jacobi_eigh(matrix):
    """Eigenpairs of a symmetric matrix via cyclic Jacobi rotations.

    Returns (eigenvalues, eigenvector columns) sorted by descending
    eigenvalue, with a deterministic sign convention (largest-magnitude
    component of each vector is positive).
    """
    n = len(matrix)
    a = [list(map(float, row)) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        scale = max(1.0, max(abs(a[i][i]) for i in range(n)))
        if off < 1e-13 * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                theta = (a[q][q] - a[p][p]) / (2.0 * apq)
                t = (1.0 if theta >= 0 else -1.0) / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c
                tau = s / (1.0 + c)
                a[p][p] -= t * apq
                a[q][q] += t * apq
                a[p][q] = a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = arp - s * (arq + tau * arp)
                        a[r][q] = a[q][r] = arq + s * (arp - tau * arq)
                for r in range(n):
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = vrp - s * (vrq + tau * vrp)
                    v[r][q] = vrq + s * (vrp - tau * vrq)
    order = sorted(range(n), key=lambda i: -a[i][i])
    eigenvalues = [a[i][i] for i in order]
    columns = []
    for i in order:
        col = [v[row][i] for row in range(n)]
        pivot = max(range(n), key=lambda r: abs(col[r]))
        if col[pivot] < 0:
            col = [-x for x in col]
        columns.append(col)
    return eigenvalues, columns


def _mode_gram(tensor, shape, mode):
    """Gram matrix of the mode-``mode`` unfolding."""
    d = shape[mode]
    d1, d2, d3 = shape
    gram = [[0.0] * d for _ in range(d)]
    if mode == 0:
        for j in range(d2):
            for k in range(d3):
                col = [float(tensor[i][j][k]) for i in range(d1)]
                for a in range(d):
                    if col[a]:
                        for b in range(d):
                            gram[a][b] += col[a] * col[b]
    elif mode == 1:
        for i in range(d1):
            for k in range(d3):
                col = [float(tensor[i][j][k]) for j in range(d2)]
                for a in range(d):
                    if col[a]:
                        for b in range(d):
                            gram[a][b] += col[a] * col[b]
    else:
        for i in range(d1):
            for j in range(d2):
                col = [float(tensor[i][j][k]) for k in range(d3)]
                for a in range(d):
                    if col[a]:
                        for b in range(d):
                            gram[a][b] += col[a] * col[b]
    return gram


def _full_core(tensor, shape, factors):
    """Contract T with all factor columns: core[a][b][c]."""
    d1, d2, d3 = shape
    u1, u2, u3 = factors  # each: list of columns
    # tmp[a][j][k] = sum_i U1[i][a] T[i][j][k]
    tmp = [[[sum(u1[a][i] * float(tensor[i][j][k]) for i in range(d1))
             for k in range(d3)] for j in range(d2)] for a in range(d1)]
    tmp2 = [[[sum(u2[b][j] * tmp[a][j][k] for j in range(d2))
              for k in range(d3)] for b in range(d2)] for a in range(d1)]
    core = [[[sum(u3[c][k] * tmp2[a][b][k] for k in range(d3))
              for c in range(d3)] for b in range(d2)] for a in range(d1)]
    return core


def _prefix_sums_sq(core, shape):
    d1, d2, d3 = shape
    ps = [[[0.0] * (d3 + 1) for _ in range(d2 + 1)] for _ in range(d1 + 1)]
    for a in range(d1):
        for b in range(d2):
            run = 0.0
            for c in range(d3):
                run += core[a][b][c] ** 2
                ps[a + 1][b + 1][c + 1] = (
                    ps[a][b + 1][c + 1] + ps[a + 1][b][c + 1]
                    - ps[a][b][c + 1] + run
                )
    return ps


def _stored_values(shape, ranks):
    d1, d2, d3 = shape
    r1, r2, r3 = ranks
    return r1 * r2 * r3 + d1 * r1 + d2 * r2 + d3 * r3


def _reconstruct(core, u1, u2, u3, shape, ranks):
    d1, d2, d3 = shape
    r1, r2, r3 = ranks
    # tmp[i][b][c] = sum_a U1[i][a] core[a][b][c]
    tmp = [[[sum(u1[i][a] * core[a][b][c] for a in range(r1))
             for c in range(r3)] for b in range(r2)] for i in range(d1)]
    tmp2 = [[[sum(u2[j][b] * tmp[i][b][c] for b in range(r2))
              for c in range(r3)] for j in range(d2)] for i in range(d1)]
    return [[[sum(u3[k][c] * tmp2[i][j][c] for c in range(r3))
              for k in range(d3)] for j in range(d2)] for i in range(d1)]


def _exact_rel_error(tensor, recon, shape):
    d1, d2, d3 = shape
    num = den = 0.0
    for i in range(d1):
        for j in range(d2):
            for k in range(d3):
                t = float(tensor[i][j][k])
                den += t * t
                diff = t - recon[i][j][k]
                num += diff * diff
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return math.sqrt(num / den)


def plan_tucker(tensor, target_rel_error, *, bytes_per_value=2, enabled=False):
    """Cheapest-storage Tucker plan meeting ``target_rel_error`` exactly.

    Raises :class:`TuckerRefused` (reporting the best candidate and its
    exact error) when no rank triple both meets the target and stores
    strictly fewer bytes than dense, header included.  Never silently
    degrades the target.
    """
    _require_enabled(enabled)
    shape = _validate_tensor(tensor)
    if not _is_number(target_rel_error) or not (0.0 <= target_rel_error < 1.0):
        raise ValueError("target_rel_error must be a finite number in [0, 1)")
    if not isinstance(bytes_per_value, int) or isinstance(bytes_per_value, bool) or bytes_per_value not in (1, 2, 4, 8):
        raise ValueError("bytes_per_value must be one of 1, 2, 4, 8")
    d1, d2, d3 = shape
    dense_bytes = d1 * d2 * d3 * bytes_per_value
    total_sq = sum(float(v) ** 2 for p in tensor for row in p for v in row)
    factors = []
    for mode in range(3):
        _, columns = _jacobi_eigh(_mode_gram(tensor, shape, mode))
        factors.append(columns)
    full_core = _full_core(tensor, shape, factors)
    ps = _prefix_sums_sq(full_core, shape)
    tol = max(float(target_rel_error), _NUMERIC_FLOOR)

    candidates = []
    for r1 in range(1, d1 + 1):
        for r2 in range(1, d2 + 1):
            for r3 in range(1, d3 + 1):
                stored = HEADER_BYTES + _stored_values(shape, (r1, r2, r3)) * bytes_per_value
                if stored >= dense_bytes:
                    continue
                kept = ps[r1][r2][r3]
                err = 0.0 if total_sq == 0.0 else math.sqrt(max(total_sq - kept, 0.0) / total_sq)
                candidates.append((stored, r1 * r2 * r3, (r1, r2, r3), err))
    if not candidates:
        raise TuckerRefused(
            f"no rank triple stores fewer than dense {dense_bytes} B "
            f"(header {HEADER_BYTES} B charged) for shape {shape}")
    candidates.sort()
    best = min(candidates, key=lambda c: c[3])
    chosen = next((c for c in candidates if c[3] <= tol), None)
    if chosen is None:
        raise TuckerRefused(
            f"no rank triple meets target {target_rel_error} with storage "
            f"< dense; best candidate ranks {best[2]} has exact rel. error "
            f"{best[3]:.6g} at {best[0]} B vs dense {dense_bytes} B")
    stored, _, ranks, _ = chosen
    r1, r2, r3 = ranks
    core = tuple(tuple(tuple(full_core[a][b][:r3]) for b in range(r2)) for a in range(r1))
    us = []
    for mode, r in enumerate(ranks):
        cols = factors[mode][:r]
        us.append(tuple(tuple(cols[a][i] for a in range(r)) for i in range(shape[mode])))
    recon = _reconstruct(core, us[0], us[1], us[2], shape, ranks)
    rel_error = _exact_rel_error(tensor, recon, shape)
    if rel_error > tol:
        raise TuckerRefused(
            f"certificate recomputation {rel_error:.6g} exceeds target "
            f"{target_rel_error}; refusing rather than reporting the estimate")
    return TuckerPlan(shape=shape, ranks=ranks, core=core, u1=us[0], u2=us[1],
                      u3=us[2], rel_error=rel_error, stored_bytes=stored,
                      dense_bytes=dense_bytes, bytes_per_value=bytes_per_value)


def slice_matvec(plan, slice_index, x, *, enabled=False):
    """Apply slice ``T[:, :, slice_index]`` (approximated) to ``x``.

    Contracts U2, then core against U3[slice_index], then U1.  The dense
    slice is never materialized.
    """
    _require_enabled(enabled)
    _validate_plan(plan)
    d1, d2, d3 = plan.shape
    r1, r2, r3 = plan.ranks
    if isinstance(slice_index, bool) or not isinstance(slice_index, int) \
            or not (0 <= slice_index < d3):
        raise ValueError(f"slice_index must be an int in [0, {d3})")
    if not isinstance(x, (list, tuple)) or len(x) != d2 or not all(_is_number(v) for v in x):
        raise ValueError(f"x must be {d2} finite numbers")
    # t[b] = sum_j U2[j][b] x[j]
    t = [sum(plan.u2[j][b] * float(x[j]) for j in range(d2)) for b in range(r2)]
    # s[a] = sum_{b,c} core[a][b][c] U3[k][c] t[b]
    u3k = plan.u3[slice_index]
    s = [sum(plan.core[a][b][c] * u3k[c] * t[b]
             for b in range(r2) for c in range(r3)) for a in range(r1)]
    return [sum(plan.u1[i][a] * s[a] for a in range(r1)) for i in range(d1)]


def reconstruct(plan, *, enabled=False):
    """Dense reconstruction.  Planner/test/certificate path only."""
    _require_enabled(enabled)
    _validate_plan(plan)
    return _reconstruct(plan.core, plan.u1, plan.u2, plan.u3, plan.shape, plan.ranks)


def verify_certificate(tensor, plan, *, enabled=False):
    """Recompute the exact relative error from scratch; refuse mismatch."""
    _require_enabled(enabled)
    shape = _validate_tensor(tensor)
    _validate_plan(plan)
    if shape != plan.shape:
        raise ValueError(f"tensor shape {shape} != plan shape {plan.shape}")
    recon = _reconstruct(plan.core, plan.u1, plan.u2, plan.u3, shape, plan.ranks)
    recomputed = _exact_rel_error(tensor, recon, shape)
    if abs(recomputed - plan.rel_error) > 1e-9 * max(1.0, recomputed):
        raise ValueError(
            f"certificate mismatch: plan reports {plan.rel_error:.6g}, "
            f"recomputed {recomputed:.6g}")
    expected_stored = HEADER_BYTES + _stored_values(shape, plan.ranks) * plan.bytes_per_value
    if plan.stored_bytes != expected_stored or plan.stored_bytes >= plan.dense_bytes:
        raise ValueError("certificate storage accounting mismatch")
    return recomputed
