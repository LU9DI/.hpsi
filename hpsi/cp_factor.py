"""Opt-in CP/PARAFAC factorization planner for a stack of weight matrices.

A 3-D weight tensor ``T`` of shape ``(d1, d2, d3)`` -- e.g. a stack of
``d3`` expert/head matrices of shape ``(d1, d2)``, or grouped QKV slices --
is approximated as a sum of ``R`` rank-1 terms (CANDECOMP/PARAFAC):

    T[i, j, k] ~= sum_r A[i, r] * B[j, r] * C[k, r]

Storage is ``R * (d1 + d2 + d3)`` values instead of ``d1 * d2 * d3`` --
linear in ``R`` with no dense core, unlike Tucker (night74), whose core
grows with the product of the mode ranks.  The price is that fitting is
non-convex: alternating least squares (ALS) from a deterministic HOSVD
initialization can land in a local minimum or a degenerate "swamp"
(collinear components with cancelling huge norms).  This planner therefore
never trusts the fit: the reported error is recomputed by explicit
reconstruction (exact Frobenius certificate), degenerate fits are
abandoned, and if no rank meets the declared target with strictly smaller
storage than dense (header charged) the planner refuses, reporting the
best error it actually achieved.

``slice_matvec`` applies one slice ``T[:, :, k]`` to a vector as
``A @ diag(C[k]) @ (B^T x)``; the dense slice is never materialized --
access without decompressing everything, per the HPSI objective.
``reconstruct`` exists only for the planner/test/certificate path.

Standalone staging module: nothing imports it, every public function
requires ``enabled=True`` exactly, all validation is fail-closed, stdlib
only.  With error > 0 the factorized tensor is *not* the same model;
whether real weight stacks are near-CP at useful ranks is an empirical
question this module does not answer.
"""

from __future__ import annotations

import math
from operator import mul as _mul
from dataclasses import dataclass

HEADER_BYTES = 16
MAX_DIM = 32
MAX_ELEMENTS = 16384
MAX_RANK = 24
MAX_SWEEPS = 50
_NUMERIC_FLOOR = 1e-12  # declared relative floor for target == 0
_DEGENERATE_LIMIT = 1e10  # factor entry magnitude above this = swamp


class CpRefused(ValueError):
    """Raised when no CP rank meets the declared target/storage."""


@dataclass(frozen=True)
class CpPlan:
    shape: tuple[int, int, int]
    rank: int
    a: tuple  # d1 x R
    b: tuple  # d2 x R
    c: tuple  # d3 x R (column norms of A/B absorbed here)
    rel_error: float  # exact, recomputed by reconstruction
    stored_bytes: int
    dense_bytes: int
    bytes_per_value: int
    sweeps: int  # ALS sweeps actually run for the accepted rank


def _require_enabled(enabled) -> None:
    if enabled is not True:
        raise ValueError("CP factorization is opt-in: pass enabled=True")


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
    if not isinstance(plan, CpPlan):
        raise ValueError("plan must be a CpPlan")
    if not (isinstance(plan.shape, tuple) and len(plan.shape) == 3
            and all(isinstance(d, int) and not isinstance(d, bool) and 2 <= d <= MAX_DIM
                    for d in plan.shape)):
        raise ValueError("plan shape invalid")
    if not (isinstance(plan.rank, int) and not isinstance(plan.rank, bool)
            and 1 <= plan.rank <= MAX_RANK):
        raise ValueError("plan rank invalid")
    for factor, d in ((plan.a, plan.shape[0]), (plan.b, plan.shape[1]),
                      (plan.c, plan.shape[2])):
        if len(factor) != d or any(len(row) != plan.rank for row in factor):
            raise ValueError("plan factor shape mismatch")
        if not all(_is_number(v) for row in factor for v in row):
            raise ValueError("plan entries must be finite numbers")


def _stored_bytes(shape, rank, bytes_per_value) -> int:
    return HEADER_BYTES + rank * sum(shape) * bytes_per_value


def _jacobi_eigen(matrix):
    """Eigenpairs of a symmetric matrix, eigenvalues descending (cyclic Jacobi)."""
    n = len(matrix)
    a = [list(row) for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-14:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-300:
                    continue
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p]) \
                    if a[p][p] != a[q][q] else math.pi / 4.0
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                for i in range(n):
                    aip, aiq = a[i][p], a[i][q]
                    a[i][p] = cos_t * aip - sin_t * aiq
                    a[i][q] = sin_t * aip + cos_t * aiq
                for i in range(n):
                    api, aqi = a[p][i], a[q][i]
                    a[p][i] = cos_t * api - sin_t * aqi
                    a[q][i] = sin_t * api + cos_t * aqi
                for i in range(n):
                    vip, viq = v[i][p], v[i][q]
                    v[i][p] = cos_t * vip - sin_t * viq
                    v[i][q] = sin_t * vip + cos_t * viq
    order = sorted(range(n), key=lambda i: -a[i][i])
    values = [a[i][i] for i in order]
    vectors = [[v[row][i] for i in order] for row in range(n)]  # columns = eigenvectors
    return values, vectors


def _mode_gram(tensor, shape, mode):
    d = shape[mode]
    d1, d2, d3 = shape
    gram = [[0.0] * d for _ in range(d)]
    if mode == 0:
        for j in range(d2):
            for k in range(d3):
                fiber = [tensor[i][j][k] for i in range(d1)]
                for p in range(d):
                    if fiber[p]:
                        for q in range(d):
                            gram[p][q] += fiber[p] * fiber[q]
    elif mode == 1:
        for i in range(d1):
            for k in range(d3):
                fiber = [tensor[i][j][k] for j in range(d2)]
                for p in range(d):
                    if fiber[p]:
                        for q in range(d):
                            gram[p][q] += fiber[p] * fiber[q]
    else:
        for i in range(d1):
            for j in range(d2):
                fiber = list(tensor[i][j])
                for p in range(d):
                    if fiber[p]:
                        for q in range(d):
                            gram[p][q] += fiber[p] * fiber[q]
    return gram


def _init_columns(tensor, shape, mode, count):
    """First `count` HOSVD eigenvector columns; LCG padding beyond the dim.

    Columns are nested in `count`, so one computation serves every rank.
    """
    d = shape[mode]
    _, vectors = _jacobi_eigen(_mode_gram(tensor, shape, mode))
    cols = []
    for r in range(min(count, d)):
        col = [vectors[i][r] for i in range(d)]
        pivot = max(range(d), key=lambda i: abs(col[i]))
        if col[pivot] < 0:
            col = [-x for x in col]
        cols.append(col)
    state = 20261218 + 1000 * mode
    for _ in range(d, count):
        col = []
        for _i in range(d):
            state = (1103515245 * state + 12345) % (2 ** 31)
            col.append(state / 2 ** 31 - 0.5)
        norm = math.sqrt(sum(v * v for v in col)) or 1.0
        cols.append([v / norm for v in col])
    return cols


def _inverse(matrix):
    """Inverse of symmetric R x R matrix; ridge escalation, None if singular."""
    r = len(matrix)
    scale = max((abs(matrix[i][i]) for i in range(r)), default=0.0) or 1.0
    for ridge in (0.0, 1e-12, 1e-9, 1e-6):
        aug = [[matrix[i][j] + (ridge * scale if i == j else 0.0) for j in range(r)]
               + [1.0 if i == j else 0.0 for j in range(r)] for i in range(r)]
        ok = True
        for col in range(r):
            pivot = max(range(col, r), key=lambda i: abs(aug[i][col]))
            if abs(aug[pivot][col]) < 1e-300:
                ok = False
                break
            aug[col], aug[pivot] = aug[pivot], aug[col]
            div = aug[col][col]
            aug[col] = [x / div for x in aug[col]]
            for i in range(r):
                if i != col and aug[i][col] != 0.0:
                    factor = aug[i][col]
                    aug[i] = [x - factor * y for x, y in zip(aug[i], aug[col])]
        if ok:
            return [row[r:] for row in aug]
    return None


def _cols(factor, rank):
    return [[row[r] for row in factor] for r in range(rank)]


def _rows(cols):
    return [list(row) for row in zip(*cols)] if cols else []


def _dot(u, v):
    return sum(map(_mul, u, v))


def _gram_cols(cols, rank):
    return [[_dot(cols[p], cols[q]) for q in range(rank)] for p in range(rank)]


def _mttkrp_cols(tensor, shape, mode, other1_cols, other2_cols, rank):
    """MTTKRP for `mode` as columns; other1/other2 are the other modes in order."""
    d1, d2, d3 = shape
    out = []
    if mode == 0:  # others: B (d2), C (d3)
        for r in range(rank):
            c_r, b_r = other2_cols[r], other1_cols[r]
            out.append([_dot([_dot(tensor[i][j], c_r) for j in range(d2)], b_r)
                        for i in range(d1)])
    elif mode == 1:  # others: A (d1), C (d3)
        for r in range(rank):
            c_r, a_r = other2_cols[r], other1_cols[r]
            s = [[_dot(tensor[i][j], c_r) for j in range(d2)] for i in range(d1)]
            out.append([_dot(col, a_r) for col in zip(*s)])
    else:  # others: A (d1), B (d2)
        for r in range(rank):
            a_r, b_r = other1_cols[r], other2_cols[r]
            acc = [0.0] * d3
            for i in range(d1):
                for j in range(d2):
                    w = a_r[i] * b_r[j]
                    acc = [x + w * y for x, y in zip(acc, tensor[i][j])]
            out.append(acc)
    return out


def _reconstruct_lists(a, b, c, shape, rank):
    d1, d2, d3 = shape
    out = []
    for i in range(d1):
        plane = []
        for j in range(d2):
            coeffs = [a[i][r] * b[j][r] for r in range(rank)]
            plane.append([_dot(coeffs, c[k]) for k in range(d3)])
        out.append(plane)
    return out


def _rel_error(tensor, approx, norm):
    if norm == 0.0:
        return 0.0
    sq = 0.0
    for plane, aplane in zip(tensor, approx):
        for row, arow in zip(plane, aplane):
            for v, av in zip(row, arow):
                sq += (v - av) ** 2
    return math.sqrt(sq) / norm


def _fit_als(tensor, shape, rank, norm, target, init_cols=None):
    """ALS fit; returns (a, b, c, rel_error, sweeps) rows, or None if degenerate.

    Stops early when the exact error meets `target`, when improvement over
    the last 8 sweeps (4 checks) is < 1e-9 (declared stagnation), or at the
    declared budget MAX_SWEEPS=50.  A refusal therefore means no rank met
    the target under this ALS budget -- not a proof that none exists.
    """
    if init_cols is None:
        init_cols = [_init_columns(tensor, shape, mode, rank) for mode in range(3)]
    cols = [[list(col) for col in init_cols[mode][:rank]] for mode in range(3)]
    history = []
    err = None
    for sweep in range(1, MAX_SWEEPS + 1):
        for mode in range(3):
            others = [cols[m] for m in range(3) if m != mode]
            g1, g2 = _gram_cols(others[0], rank), _gram_cols(others[1], rank)
            normal = [[g1[p][q] * g2[p][q] for q in range(rank)] for p in range(rank)]
            inv = _inverse(normal)
            if inv is None:
                return None
            rhs_cols = _mttkrp_cols(tensor, shape, mode, others[0], others[1], rank)
            # new factor rows solve X @ normal = rhs  <=>  X = rhs @ inv
            rhs_rows = _rows(rhs_cols)
            solved_rows = [[_dot(row, [inv[t][s] for t in range(rank)])
                            for s in range(rank)] for row in rhs_rows]
            cols[mode] = _cols(solved_rows, rank)
        for mode in (0, 1):  # normalize A/B columns, absorb norms into C
            for r in range(rank):
                col_norm = math.sqrt(_dot(cols[mode][r], cols[mode][r]))
                if col_norm == 0.0 or not math.isfinite(col_norm):
                    return None
                cols[mode][r] = [v / col_norm for v in cols[mode][r]]
                cols[2][r] = [v * col_norm for v in cols[2][r]]
        if any(abs(v) > _DEGENERATE_LIMIT or not math.isfinite(v)
               for factor in cols for col in factor for v in col):
            return None
        if sweep % 2 and sweep != MAX_SWEEPS:
            continue
        rows = [_rows(c) for c in cols]
        err = _rel_error(tensor, _reconstruct_lists(*rows, shape, rank), norm)
        history.append(err)
        if err <= target:
            return rows[0], rows[1], rows[2], err, sweep
        if len(history) > 4 and history[-5] - err < 1e-9:
            return rows[0], rows[1], rows[2], err, sweep
    rows = [_rows(c) for c in cols]
    return rows[0], rows[1], rows[2], err, MAX_SWEEPS


def plan_cp(tensor, target_rel_error, bytes_per_value=2, max_rank=None, *, enabled=False):
    """Cheapest CP rank meeting `target_rel_error` with storage < dense.

    Ranks are tried in increasing storage order; the first whose exact
    (reconstruction-recomputed) error meets the target wins.  Refuses
    (``CpRefused``) if none does, naming the best error achieved.
    """
    _require_enabled(enabled)
    shape = _validate_tensor(tensor)
    if not _is_number(target_rel_error) or not (0.0 <= target_rel_error < 1.0):
        raise ValueError("target_rel_error must be a finite number in [0, 1)")
    if bytes_per_value not in (1, 2, 4, 8) or isinstance(bytes_per_value, bool) \
            or not isinstance(bytes_per_value, int):
        raise ValueError("bytes_per_value must be one of 1, 2, 4, 8 (int)")
    if max_rank is not None and (not isinstance(max_rank, int)
                                 or isinstance(max_rank, bool)
                                 or not (1 <= max_rank <= MAX_RANK)):
        raise ValueError(f"max_rank must be an int in [1, {MAX_RANK}]")
    dense_bytes = shape[0] * shape[1] * shape[2] * bytes_per_value
    norm = math.sqrt(sum(v * v for plane in tensor for row in plane for v in row))
    effective_target = max(float(target_rel_error), _NUMERIC_FLOOR) \
        if target_rel_error == 0 else float(target_rel_error)
    rank_cap = max_rank if max_rank is not None else MAX_RANK
    best = None  # (err, rank)
    init_cols = None  # HOSVD columns, computed once, nested across ranks
    degenerate = []
    for rank in range(1, rank_cap + 1):
        stored = _stored_bytes(shape, rank, bytes_per_value)
        if stored >= dense_bytes:
            break  # storage grows with rank; nothing cheaper beyond
        if norm == 0.0:
            zeros = lambda d: tuple(tuple(0.0 for _ in range(rank)) for _ in range(d))
            return CpPlan(shape, rank, zeros(shape[0]), zeros(shape[1]),
                          zeros(shape[2]), 0.0, stored, dense_bytes,
                          bytes_per_value, 0)
        if init_cols is None:
            init_cols = [_init_columns(tensor, shape, mode, rank_cap)
                         for mode in range(3)]
        fit = _fit_als(tensor, shape, rank, norm, effective_target, init_cols)
        if fit is None:
            degenerate.append(rank)
            continue
        a, b, c, err, sweeps = fit
        if best is None or err < best[0]:
            best = (err, rank)
        if err <= effective_target:
            # certificate: recompute from the exact tuples being returned
            a_t = tuple(tuple(row) for row in a)
            b_t = tuple(tuple(row) for row in b)
            c_t = tuple(tuple(row) for row in c)
            approx = _reconstruct_lists(a_t, b_t, c_t, shape, rank)
            cert_err = _rel_error(tensor, approx, norm)
            if cert_err > effective_target:
                raise CpRefused(
                    f"certificate recomputation {cert_err:.6g} exceeds target "
                    f"{target_rel_error:.6g} at rank {rank}; refusing")
            return CpPlan(shape, rank, a_t, b_t, c_t, cert_err, stored,
                          dense_bytes, bytes_per_value, sweeps)
    detail = (f"best exact rel_error {best[0]:.6g} at rank {best[1]}"
              if best else "no non-degenerate fit")
    if degenerate:
        detail += f"; degenerate ranks abandoned: {degenerate}"
    raise CpRefused(
        f"no CP rank meets target {target_rel_error:.6g} with storage < dense "
        f"({dense_bytes} B); {detail}")


def reconstruct(plan, *, enabled=False):
    """Dense reconstruction -- planner/test/certificate path only."""
    _require_enabled(enabled)
    _validate_plan(plan)
    approx = _reconstruct_lists(plan.a, plan.b, plan.c, plan.shape, plan.rank)
    return tuple(tuple(tuple(row) for row in plane) for plane in approx)


def slice_matvec(plan, k, x, *, enabled=False):
    """Apply slice ``T[:, :, k]`` to ``x`` without materializing the slice."""
    _require_enabled(enabled)
    _validate_plan(plan)
    d1, d2, d3 = plan.shape
    if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k < d3):
        raise ValueError(f"slice index k must be an int in [0, {d3})")
    if not isinstance(x, (list, tuple)) or len(x) != d2 \
            or not all(_is_number(v) for v in x):
        raise ValueError(f"x must be {d2} finite numbers (no bool/NaN/inf)")
    projected = [sum(plan.b[j][r] * x[j] for j in range(d2)) * plan.c[k][r]
                 for r in range(plan.rank)]
    return tuple(sum(plan.a[i][r] * projected[r] for r in range(plan.rank))
                 for i in range(d1))


def verify_certificate(tensor, plan, *, enabled=False):
    """Recompute error and storage from scratch; refuse any mismatch."""
    _require_enabled(enabled)
    shape = _validate_tensor(tensor)
    _validate_plan(plan)
    if shape != plan.shape:
        raise ValueError("tensor shape does not match plan shape")
    if plan.bytes_per_value not in (1, 2, 4, 8) \
            or not isinstance(plan.bytes_per_value, int) \
            or isinstance(plan.bytes_per_value, bool):
        raise ValueError("plan bytes_per_value invalid")
    stored = _stored_bytes(shape, plan.rank, plan.bytes_per_value)
    dense = shape[0] * shape[1] * shape[2] * plan.bytes_per_value
    if stored != plan.stored_bytes or dense != plan.dense_bytes:
        raise ValueError("plan storage accounting mismatch")
    norm = math.sqrt(sum(v * v for plane in tensor for row in plane for v in row))
    approx = _reconstruct_lists(plan.a, plan.b, plan.c, shape, plan.rank)
    err = _rel_error(tensor, approx, norm)
    if not _is_number(plan.rel_error) or abs(err - plan.rel_error) > 1e-9 * max(1.0, err):
        raise ValueError(
            f"certificate mismatch: recomputed {err:.12g} vs plan {plan.rel_error!r}")
    return err
