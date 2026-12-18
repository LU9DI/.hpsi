"""Opt-in tensor-train (TT / MPS, MPO form) weight factorization planner.

A dense weight matrix W (m x n) with m = prod(row_factors) and
n = prod(col_factors), k = len(row_factors) modes, is approximated by

    W[(i1..ik), (j1..jk)] ~= sum over bonds a1..a_{k-1} of
        G1[1, i1, j1, a1] * G2[a1, i2, j2, a2] * ... * Gk[a_{k-1}, ik, jk, 1]

Storage is sum_t a_{t-1} * i_t * j_t * a_t values instead of m*n.
The factors come from TT-SVD: successive truncated SVDs of the
interleaved unfoldings (i1,j1 | i2,j2,...), then (a1,i2,j2 | i3,j3,...).
`plan_tensor_train` scans bond caps R = 1, 2, ... ascending (storage is
monotone in R, so the first cap meeting the declared target is the
cheapest), recomputes the *exact* Frobenius error of each candidate by
reconstruction inside the planner, and fails closed: it refuses when no
cap up to `max_rank` meets the target, or when the factorized storage
(metadata charged) is not strictly smaller than dense. It never silently
degrades the target.

`tensor_train_matvec` is the inference path: it contracts the cores with
the input vector mode by mode and never materializes W -- access without
decompressing everything, which is the HPSI objective. `reconstruct`
exists only for the planner, tests and the certificate, and is labelled
as such. `verify_certificate` recomputes the error from scratch and
refuses a matrix that does not match the plan's claim.

Honest scope: with error > 0 this is not the same model. The certificate
covers exactly the matrix handed to the planner. Whether real weights
have low TT rank under a given factorization of the dimensions is an
empirical question not measured here (no model download in this slice).

Stdlib only. Every public function requires enabled=True exactly
(opt-in strict, fail-closed); nothing imports this module by default, so
default behaviour is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_DIM = 64
MAX_ENTRIES = 4096
MAX_MODES = 4
MAX_RANK_CAP = 64
# Declared numerical floor for a zero target: exact structure still
# leaves float residue. The certificate reports the recomputed value,
# never the floor.
ZERO_TARGET_FLOOR = 1e-12
HEADER_BYTES = 16
PER_CORE_BYTES = 8
_ALLOWED_BYTES_PER_VALUE = (1, 2, 4, 8)


@dataclass(frozen=True)
class TensorTrainPlan:
    row_factors: tuple
    col_factors: tuple
    ranks: tuple  # bond ranks a1..a_{k-1}
    cores: tuple  # tuple per mode of flat tuples, index ((a_prev*i + ii)*j + jj)*a_next + a
    rows: int
    cols: int
    target_rel_error: float
    rel_error: float  # exact, recomputed in the planner
    storage_bytes: int
    dense_bytes: int
    bytes_per_value: int


def _require_enabled(enabled):
    if enabled is not True:
        raise ValueError("tensor-train factorization is opt-in: pass enabled=True")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_matrix(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise ValueError("matrix must be a non-empty list of rows")
    rows = len(matrix)
    if rows > MAX_DIM:
        raise ValueError(f"rows {rows} exceeds cap {MAX_DIM} (chunking is the caller's job)")
    cols = None
    out = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each row must be a non-empty list")
        if cols is None:
            cols = len(row)
            if cols > MAX_DIM:
                raise ValueError(f"cols {cols} exceeds cap {MAX_DIM}")
            if rows * cols > MAX_ENTRIES:
                raise ValueError(f"entries {rows * cols} exceeds cap {MAX_ENTRIES}")
        elif len(row) != cols:
            raise ValueError("ragged matrix")
        for v in row:
            if not _is_number(v):
                raise ValueError("entries must be finite non-bool numbers")
        out.append([float(v) for v in row])
    return out, rows, cols


def _validate_factors(row_factors, col_factors, rows, cols):
    for name, fac, dim in (("row_factors", row_factors, rows),
                           ("col_factors", col_factors, cols)):
        if not isinstance(fac, (list, tuple)):
            raise ValueError(f"{name} must be a tuple of ints")
        if not (2 <= len(fac) <= MAX_MODES):
            raise ValueError(f"{name} must have 2..{MAX_MODES} modes")
        for f in fac:
            if not isinstance(f, int) or isinstance(f, bool) or f < 2:
                raise ValueError(f"{name} entries must be ints >= 2")
        if math.prod(fac) != dim:
            raise ValueError(f"prod({name})={math.prod(fac)} != dimension {dim}")
    if len(row_factors) != len(col_factors):
        raise ValueError("row_factors and col_factors must have the same number of modes")
    return tuple(row_factors), tuple(col_factors)


def _validate_plan(plan):
    if not isinstance(plan, TensorTrainPlan):
        raise ValueError("plan must be a TensorTrainPlan")
    rf, cf = _validate_factors(plan.row_factors, plan.col_factors, plan.rows, plan.cols)
    k = len(rf)
    if len(plan.ranks) != k - 1 or len(plan.cores) != k:
        raise ValueError("plan ranks/cores inconsistent with modes")
    bonds = (1,) + tuple(plan.ranks) + (1,)
    for b in plan.ranks:
        if not isinstance(b, int) or isinstance(b, bool) or b < 1:
            raise ValueError("bond ranks must be ints >= 1")
    for t in range(k):
        expect = bonds[t] * rf[t] * cf[t] * bonds[t + 1]
        core = plan.cores[t]
        if not isinstance(core, (list, tuple)) or len(core) != expect:
            raise ValueError(f"core {t} has wrong size")
        for v in core:
            if not _is_number(v):
                raise ValueError("core entries must be finite non-bool numbers")
    if plan.bytes_per_value not in _ALLOWED_BYTES_PER_VALUE:
        raise ValueError("bytes_per_value not allowed")
    return rf, cf, bonds


def _storage_bytes(rf, cf, ranks, bytes_per_value):
    bonds = (1,) + tuple(ranks) + (1,)
    params = sum(bonds[t] * rf[t] * cf[t] * bonds[t + 1] for t in range(len(rf)))
    return params * bytes_per_value + HEADER_BYTES + PER_CORE_BYTES * len(rf), params


def _svd(matrix):
    """Full SVD of a small dense matrix via one-sided Jacobi.

    Returns (U, sigmas, Vt) with A ~= U diag(sigmas) Vt, sigmas sorted
    descending. One-sided Jacobi on A directly (not the Gram matrix,
    which squares the spectrum and buries small singular values).
    Zero columns yield zero U columns and sigma 0.
    """
    p = len(matrix)
    q = len(matrix[0])
    transposed = p < q
    a = [[matrix[r][c] for r in range(p)] for c in range(q)] if transposed else \
        [row[:] for row in matrix]
    rows, cols = len(a), len(a[0])
    # Work column-wise: cols_vec[j] is column j.
    cols_vec = [[a[r][j] for r in range(rows)] for j in range(cols)]
    v = [[1.0 if i == j else 0.0 for j in range(cols)] for i in range(cols)]
    v_cols = [[v[r][j] for r in range(cols)] for j in range(cols)]
    for _ in range(100):
        off = 0.0
        for i in range(cols):
            for j in range(i + 1, cols):
                ci, cj = cols_vec[i], cols_vec[j]
                alpha = sum(x * x for x in ci)
                beta = sum(x * x for x in cj)
                gamma = sum(x * y for x, y in zip(ci, cj))
                if alpha == 0.0 or beta == 0.0:
                    continue
                off = max(off, abs(gamma) / math.sqrt(alpha * beta))
                if abs(gamma) <= 1e-15 * math.sqrt(alpha * beta):
                    continue
                zeta = (beta - alpha) / (2.0 * gamma)
                t = math.copysign(1.0, zeta) / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = c * t
                cols_vec[i] = [c * x - s * y for x, y in zip(ci, cj)]
                cols_vec[j] = [s * x + c * y for x, y in zip(ci, cj)]
                vi, vj = v_cols[i], v_cols[j]
                v_cols[i] = [c * x - s * y for x, y in zip(vi, vj)]
                v_cols[j] = [s * x + c * y for x, y in zip(vi, vj)]
        if off <= 1e-15:
            break
    sigmas = [math.sqrt(sum(x * x for x in col)) for col in cols_vec]
    order = sorted(range(cols), key=lambda j: -sigmas[j])
    sigmas = [sigmas[j] for j in order]
    u_cols = []
    for j in order:
        if sigmas[len(u_cols)] > 0.0:
            u_cols.append([x / sigmas[len(u_cols)] for x in cols_vec[j]])
        else:
            u_cols.append([0.0] * rows)
    v_cols = [v_cols[j] for j in order]
    # U: rows x cols; Vt: cols x cols with Vt[j] = v_cols[j] as a row.
    u = [[u_cols[j][r] for j in range(cols)] for r in range(rows)]
    vt = [v_cols[j][:] for j in range(cols)]
    if not transposed:
        return u, sigmas, vt
    # We decomposed A^T = u diag(s) vt, so A = vt^T diag(s) u^T.
    u_orig = [[vt[j][r] for j in range(cols)] for r in range(cols)]
    vt_orig = [[u[r][j] for r in range(rows)] for j in range(cols)]
    return u_orig, sigmas, vt_orig


def _digits(index, factors):
    out = []
    for f in reversed(factors):
        out.append(index % f)
        index //= f
    return list(reversed(out))


def _tt_svd(matrix, rf, cf, cap, delta_abs):
    """TT-SVD with bond cap and per-step tail-energy budget delta_abs:
    each bond is the smallest rank <= cap whose discarded singular
    energy is <= delta_abs (classic TT-SVD truncation), so bonds shrink
    below the cap when the structure allows. Returns (ranks, cores)."""
    k = len(rf)
    rows, cols = len(matrix), len(matrix[0])
    # Interleaved tensor flat in mode order (i1,j1,i2,j2,...,ik,jk),
    # row-major over that mode list.
    modes = []
    for t in range(k):
        modes += [rf[t], cf[t]]
    flat = [0.0] * (rows * cols)
    strides = []
    acc = 1
    for d in reversed(modes):
        strides.append(acc)
        acc *= d
    strides = list(reversed(strides))
    for r in range(rows):
        rd = _digits(r, rf)
        for c in range(cols):
            cd = _digits(c, cf)
            idx = 0
            for t in range(k):
                idx += rd[t] * strides[2 * t] + cd[t] * strides[2 * t + 1]
            flat[idx] = matrix[r][c]
    cores = []
    ranks = []
    a_prev = 1
    rest = flat  # flat over modes (a_prev?, it, jt, i_{t+1}, j_{t+1}, ...)
    for t in range(k - 1):
        head = a_prev * rf[t] * cf[t]
        tail = len(rest) // head
        mat = [rest[i * tail:(i + 1) * tail] for i in range(head)]
        u, sigmas, vt = _svd(mat)
        # Smallest rank whose discarded tail energy fits the budget.
        tail_energy = [0.0] * (len(sigmas) + 1)
        for i in range(len(sigmas) - 1, -1, -1):
            tail_energy[i] = tail_energy[i + 1] + sigmas[i] * sigmas[i]
        rank = len(sigmas)
        for r in range(len(sigmas) + 1):
            if math.sqrt(tail_energy[r]) <= delta_abs:
                rank = r
                break
        rank = max(1, min(cap, head, tail, rank))
        ranks.append(rank)
        # Core t: U[:, :rank] reshaped (a_prev, it, jt, rank), flat with
        # rank as fastest index: core[((a*it+ii)*jt+jj)*rank + b].
        core = [0.0] * (head * rank)
        for i in range(head):
            for b in range(rank):
                core[i * rank + b] = u[i][b]
        cores.append(tuple(core))
        # Remainder: diag(sigmas[:rank]) @ vt[:rank], flat (rank, tail).
        rest = [sigmas[b] * vt[b][j] for b in range(rank) for j in range(tail)]
        a_prev = rank
    # Last core: rest reshaped (a_prev, ik, jk, 1) -- already flat in
    # that order.
    cores.append(tuple(rest))
    return tuple(ranks), tuple(cores)


def _core_value(plan_bonds, rf, cf, cores, t, a_prev, ii, jj, a_next):
    core = cores[t]
    return core[((a_prev * rf[t] + ii) * cf[t] + jj) * plan_bonds[t + 1] + a_next]


def reconstruct(plan, *, enabled=False):
    """Rebuild the dense matrix. Planner/test/certificate use ONLY --
    the inference path is tensor_train_matvec, which never does this."""
    _require_enabled(enabled)
    rf, cf, bonds = _validate_plan(plan)
    k = len(rf)
    out = [[0.0] * plan.cols for _ in range(plan.rows)]
    for r in range(plan.rows):
        rd = _digits(r, rf)
        for c in range(plan.cols):
            cd = _digits(c, cf)
            # Contract bonds left to right.
            state = [1.0]
            for t in range(k):
                nxt = [0.0] * bonds[t + 1]
                for a_prev, val in enumerate(state):
                    if val == 0.0:
                        continue
                    for a_next in range(bonds[t + 1]):
                        nxt[a_next] += val * _core_value(
                            bonds, rf, cf, plan.cores, t, a_prev, rd[t], cd[t], a_next)
                state = nxt
            out[r][c] = state[0]
    return out


def _exact_rel_error(matrix, approx):
    num = 0.0
    den = 0.0
    for row_a, row_b in zip(matrix, approx):
        for a, b in zip(row_a, row_b):
            num += (a - b) * (a - b)
            den += a * a
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return math.sqrt(num / den)


def plan_tensor_train(matrix, row_factors, col_factors, *,
                      target_rel_error, max_rank=16, bytes_per_value=2,
                      enabled=False):
    """Cheapest bond cap whose exact relative Frobenius error meets the
    declared target, or ValueError (fail-closed)."""
    _require_enabled(enabled)
    mat, rows, cols = _validate_matrix(matrix)
    rf, cf = _validate_factors(row_factors, col_factors, rows, cols)
    if not _is_number(target_rel_error) or not (0.0 <= target_rel_error < 1.0):
        raise ValueError("target_rel_error must be a finite number in [0, 1)")
    if not isinstance(max_rank, int) or isinstance(max_rank, bool) \
            or not (1 <= max_rank <= MAX_RANK_CAP):
        raise ValueError(f"max_rank must be an int in [1, {MAX_RANK_CAP}]")
    if bytes_per_value not in _ALLOWED_BYTES_PER_VALUE:
        raise ValueError(f"bytes_per_value must be one of {_ALLOWED_BYTES_PER_VALUE}")
    dense_bytes = rows * cols * bytes_per_value
    limit = target_rel_error if target_rel_error > 0 else ZERO_TARGET_FLOOR
    fro = math.sqrt(sum(v * v for row in mat for v in row))
    # Per-step TT-SVD budget: total truncation <= sqrt(k-1)*delta.
    delta_abs = limit * fro / math.sqrt(len(rf) - 1)
    prev_ranks = None
    for cap in range(1, max_rank + 1):
        ranks, cores = _tt_svd(mat, rf, cf, cap, delta_abs)
        if ranks == prev_ranks:
            break  # cap no longer binds; larger caps change nothing
        prev_ranks = ranks
        storage, _params = _storage_bytes(rf, cf, ranks, bytes_per_value)
        if storage >= dense_bytes:
            raise ValueError(
                f"refused: bond cap {cap} storage {storage}B >= dense "
                f"{dense_bytes}B and storage only grows with cap; "
                f"target {target_rel_error} not reachable cheaper than dense")
        candidate = TensorTrainPlan(
            row_factors=rf, col_factors=cf, ranks=ranks, cores=cores,
            rows=rows, cols=cols, target_rel_error=float(target_rel_error),
            rel_error=0.0, storage_bytes=storage, dense_bytes=dense_bytes,
            bytes_per_value=bytes_per_value)
        err = _exact_rel_error(mat, reconstruct(candidate, enabled=True))
        if err <= limit:
            return TensorTrainPlan(
                row_factors=rf, col_factors=cf, ranks=ranks, cores=cores,
                rows=rows, cols=cols, target_rel_error=float(target_rel_error),
                rel_error=err, storage_bytes=storage, dense_bytes=dense_bytes,
                bytes_per_value=bytes_per_value)
    raise ValueError(
        f"refused: no bond cap <= max_rank={max_rank} meets target "
        f"rel_error {target_rel_error}; raise max_rank or relax the target "
        f"explicitly (never degraded silently)")


def tensor_train_matvec(plan, x, *, enabled=False):
    """y = W_approx @ x contracting cores mode by mode; W is never
    materialized. State after mode t is indexed by
    (i1..it, a_t, j_{t+1}..jk)."""
    _require_enabled(enabled)
    rf, cf, bonds = _validate_plan(plan)
    if not isinstance(x, (list, tuple)) or len(x) != plan.cols:
        raise ValueError(f"x must have length {plan.cols}")
    for v in x:
        if not _is_number(v):
            raise ValueError("x entries must be finite non-bool numbers")
    k = len(rf)
    # state: dict keyed by tuple (i_digits_so_far, a, j_digits_remaining)
    state = {}
    for c in range(plan.cols):
        state[((), 0, tuple(_digits(c, cf)))] = float(x[c])
    for t in range(k):
        nxt = {}
        for (i_done, a_prev, j_rest), val in state.items():
            if val == 0.0:
                continue
            jj, j_tail = j_rest[0], j_rest[1:]
            for ii in range(rf[t]):
                for a_next in range(bonds[t + 1]):
                    g = _core_value(bonds, rf, cf, plan.cores, t, a_prev, ii, jj, a_next)
                    if g == 0.0:
                        continue
                    key = (i_done + (ii,), a_next, j_tail)
                    nxt[key] = nxt.get(key, 0.0) + val * g
        state = nxt
    y = [0.0] * plan.rows
    for (i_done, _a, _j), val in state.items():
        r = 0
        for d, f in zip(i_done, rf):
            r = r * f + d
        y[r] += val
    return y


def verify_certificate(plan, matrix, *, enabled=False):
    """Recompute the exact error from scratch; refuse if the matrix does
    not match the plan's claim or exceeds its declared target.
    Returns the recomputed relative error."""
    _require_enabled(enabled)
    _validate_plan(plan)
    mat, rows, cols = _validate_matrix(matrix)
    if (rows, cols) != (plan.rows, plan.cols):
        raise ValueError("matrix shape does not match plan")
    err = _exact_rel_error(mat, reconstruct(plan, enabled=True))
    limit = plan.target_rel_error if plan.target_rel_error > 0 else ZERO_TARGET_FLOOR
    if err > limit:
        raise ValueError(
            f"certificate refused: recomputed rel_error {err} exceeds "
            f"declared target {plan.target_rel_error}")
    if abs(err - plan.rel_error) > 1e-9 + 1e-9 * plan.rel_error:
        raise ValueError(
            f"certificate refused: recomputed rel_error {err} does not "
            f"match plan claim {plan.rel_error} (different matrix?)")
    return err
