"""Opt-in Monarch weight factorization planner.

A Monarch matrix is a product of two block-diagonal matrices separated
by a reshape-transpose permutation.  With row index (r1, r2),
r1 in [0, p), r2 in [0, q), m = p*q, and column index (j1, j2),
j1 in [0, s), j2 in [0, t), n = s*t, this module uses the entry form

    M[(r1, r2), (j1, j2)] = L[r2][r1][j1] * R[j1][r2][j2]

where L is q blocks of p x s and R is s blocks of q x t.  Storage is
q*p*s + s*q*t values instead of m*n (for a square n = b*b matrix with
p = q = s = t = b: 2*b**3 = 2*n**1.5 instead of n**2).

Fitting is exact per slice, not iterative: for fixed (r2, j1) the slice
S[r1][j2] = W[(r1, r2), (j1, j2)] must equal the outer product
L[r2][:, j1] (x) R[j1][r2, :], i.e. a rank-1 matrix, and slices for
different (r2, j1) share no parameters.  So the Frobenius-optimal
Monarch fit for a given geometry is the best rank-1 approximation of
each slice independently (Eckart-Young), computed here from the top
eigenpair of the slice Gram matrix via a cyclic Jacobi eigensolver
(stdlib only).  The planner tries candidate geometries from cheapest
storage upward, recomputes the *exact* Frobenius error of each by
reconstruction, and fails closed: it refuses when no candidate meets
the declared target or when factorized storage (header charged) is
not strictly smaller than dense.  It never silently degrades the
target, and a refusal reports the best candidate and its exact error.

`monarch_matvec` is the inference path: it contracts R first, then L,
and never materializes W -- access without decompressing everything,
which is the HPSI objective.  `reconstruct` exists only for the
planner, tests and the certificate, and is labelled as such.
`verify_certificate` recomputes the error from scratch and refuses a
matrix that does not match the plan's claim.

Honest scope: with error > 0 this is not the same model.  The
certificate covers exactly the matrix handed to the planner.  Whether
real weights are close to Monarch under some geometry is an empirical
question not measured here (no model download in this slice).  This
is a single Monarch factor (two block-diagonals, one permutation);
stacked/deeper Monarch or butterfly variants are not implemented.

Stdlib only.  Every public function requires enabled=True exactly
(opt-in strict, fail-closed); nothing imports this module by default,
so default behaviour is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_DIM = 64
MAX_ENTRIES = 4096
# Declared numerical floor for a zero target: exact structure still
# leaves float residue.  The certificate reports the recomputed value,
# never the floor.
ZERO_TARGET_FLOOR = 1e-12
HEADER_BYTES = 16
_ALLOWED_BYTES_PER_VALUE = (1, 2, 4, 8)


@dataclass(frozen=True)
class MonarchPlan:
    # Geometry: rows m = p*q, cols n = s*t.
    p: int
    q: int
    s: int
    t: int
    # L[r2][r1][j1], R[j1][r2][j2]; nested tuples.
    left: tuple
    right: tuple
    rows: int
    cols: int
    target_rel_error: float
    rel_error: float  # exact, recomputed in the planner
    storage_bytes: int
    dense_bytes: int
    bytes_per_value: int

    @property
    def stored_values(self):
        return self.q * self.p * self.s + self.s * self.q * self.t


def _require_enabled(enabled):
    if enabled is not True:
        raise ValueError("Monarch factorization is opt-in: pass enabled=True")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_matrix(matrix):
    if not isinstance(matrix, (list, tuple)) or not matrix:
        raise ValueError("matrix must be a non-empty list of rows")
    rows = len(matrix)
    if rows > MAX_DIM:
        raise ValueError("rows exceed cap %d" % MAX_DIM)
    cols = None
    out = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or not row:
            raise ValueError("each row must be a non-empty list")
        if cols is None:
            cols = len(row)
            if cols > MAX_DIM:
                raise ValueError("cols exceed cap %d" % MAX_DIM)
        elif len(row) != cols:
            raise ValueError("matrix is ragged")
        vals = []
        for v in row:
            if not _is_number(v):
                raise ValueError("entries must be finite numbers (no bool/NaN/inf)")
            vals.append(float(v))
        out.append(tuple(vals))
    if rows * cols > MAX_ENTRIES:
        raise ValueError("entries exceed cap %d" % MAX_ENTRIES)
    return tuple(out), rows, cols


def _validate_target(target):
    if not _is_number(target) or not (0.0 <= float(target) < 1.0):
        raise ValueError("target_rel_error must be a finite number in [0, 1)")
    return float(target)


def _validate_bpv(bpv):
    if isinstance(bpv, bool) or bpv not in _ALLOWED_BYTES_PER_VALUE:
        raise ValueError("bytes_per_value must be one of %r" % (_ALLOWED_BYTES_PER_VALUE,))
    return int(bpv)


def _geometries(rows, cols, requested):
    """Candidate (p, q, s, t) with all factors >= 2, cheapest first."""
    if requested is None:
        cand = []
        for p in range(2, rows):
            if rows % p:
                continue
            q = rows // p
            if q < 2:
                continue
            for s in range(2, cols):
                if cols % s:
                    continue
                t = cols // s
                if t < 2:
                    continue
                cand.append((p, q, s, t))
    else:
        if not isinstance(requested, (list, tuple)) or not requested:
            raise ValueError("geometries must be a non-empty list of (p, s) pairs")
        cand = []
        seen = set()
        for item in requested:
            if (not isinstance(item, (list, tuple)) or len(item) != 2
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in item)):
                raise ValueError("each geometry must be a (p, s) pair of ints")
            p, s = item
            if p < 2 or s < 2 or rows % p or cols % s:
                raise ValueError("geometry (p, s) must divide (rows, cols) with p, s >= 2")
            q, t = rows // p, cols // s
            if q < 2 or t < 2:
                raise ValueError("geometry must leave q, t >= 2")
            if (p, s) in seen:
                raise ValueError("duplicate geometry")
            seen.add((p, s))
            cand.append((p, q, s, t))
    if not cand:
        raise ValueError(
            "no Monarch geometry: rows and cols each need a divisor "
            "leaving both factors >= 2")
    cand.sort(key=lambda g: (g[1] * g[0] * g[2] + g[2] * g[1] * g[3], g))
    return cand


def _jacobi_top_eigenpair(gram):
    """Top eigenpair of a small symmetric matrix via cyclic Jacobi.

    Returns (eigenvalue, unit eigenvector tuple).  Deterministic:
    fixed sweep order, sign canonicalized on the largest component.
    """
    n = len(gram)
    a = [list(row) for row in gram]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off <= 1e-15 * max(1.0, max(abs(a[i][i]) for i in range(n))):
            break
        for i in range(n - 1):
            for j in range(i + 1, n):
                if abs(a[i][j]) <= 1e-14 * max(1.0, abs(a[i][i]), abs(a[j][j])):
                    continue
                theta = 0.5 * math.atan2(2.0 * a[i][j], a[j][j] - a[i][i]) \
                    if a[i][i] != a[j][j] else math.pi / 4.0
                # Rotate so that a[i][j] is annihilated; sign convention
                # only affects eigenvector sign, canonicalized below.
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    aik, ajk = a[i][k], a[j][k]
                    a[i][k] = c * aik - s * ajk
                    a[j][k] = s * aik + c * ajk
                for k in range(n):
                    aki, akj = a[k][i], a[k][j]
                    a[k][i] = c * aki - s * akj
                    a[k][j] = s * aki + c * akj
                for k in range(n):
                    vki, vkj = v[k][i], v[k][j]
                    v[k][i] = c * vki - s * vkj
                    v[k][j] = s * vki + c * vkj
    idx = max(range(n), key=lambda i: a[i][i])
    vec = [v[k][idx] for k in range(n)]
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    vec = [x / norm for x in vec]
    pivot = max(range(n), key=lambda i: abs(vec[i]))
    if vec[pivot] < 0:
        vec = [-x for x in vec]
    return a[idx][idx], tuple(vec)


def _fit(w, p, q, s, t):
    """Frobenius-optimal Monarch factors for one geometry (per-slice rank-1)."""
    left = [[[0.0] * s for _ in range(p)] for _ in range(q)]
    right = [[[0.0] * t for _ in range(q)] for _ in range(s)]
    for r2 in range(q):
        for j1 in range(s):
            # Slice S[r1][j2] = W[r1*q + r2][j1*t + j2].
            slice_ = [[w[r1 * q + r2][j1 * t + j2] for j2 in range(t)]
                      for r1 in range(p)]
            # Gram on the smaller side of the slice (same top singular
            # value); the other singular vector is recovered by applying
            # the slice.  Keeps the Jacobi eigensolver small.
            if t <= p:
                gram = [[sum(slice_[r1][a] * slice_[r1][b] for r1 in range(p))
                         for b in range(t)] for a in range(t)]
                lam, vec = _jacobi_top_eigenpair(gram)
                if lam <= 0.0:
                    continue  # zero slice: factors stay zero
                sigma = math.sqrt(lam)
                uvec = [sum(slice_[r1][j2] * vec[j2] for j2 in range(t)) / sigma
                        for r1 in range(p)]
                vvec = list(vec)
            else:
                gram = [[sum(slice_[a][j2] * slice_[b][j2] for j2 in range(t))
                         for b in range(p)] for a in range(p)]
                lam, uvec_t = _jacobi_top_eigenpair(gram)
                if lam <= 0.0:
                    continue
                sigma = math.sqrt(lam)
                uvec = list(uvec_t)
                vvec = [sum(slice_[r1][j2] * uvec[r1] for r1 in range(p)) / sigma
                        for j2 in range(t)]
            root = math.sqrt(sigma)
            for r1 in range(p):
                left[r2][r1][j1] = uvec[r1] * root
            for j2 in range(t):
                right[j1][r2][j2] = vvec[j2] * root
    left_t = tuple(tuple(tuple(row) for row in block) for block in left)
    right_t = tuple(tuple(tuple(row) for row in block) for block in right)
    return left_t, right_t


def _reconstruct(plan_like):
    p, q, s, t, left, right = plan_like
    rows, cols = p * q, s * t
    out = [[0.0] * cols for _ in range(rows)]
    for r1 in range(p):
        for r2 in range(q):
            row = out[r1 * q + r2]
            for j1 in range(s):
                lv = left[r2][r1][j1]
                if lv == 0.0:
                    continue
                rrow = right[j1][r2]
                base = j1 * t
                for j2 in range(t):
                    row[base + j2] = lv * rrow[j2]
    return tuple(tuple(r) for r in out)


def _rel_error(w, approx):
    num = den = 0.0
    for wr, ar in zip(w, approx):
        for wv, av in zip(wr, ar):
            num += (wv - av) ** 2
            den += wv ** 2
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return math.sqrt(num / den)


def plan_monarch(matrix, target_rel_error, *, enabled=False,
                 geometries=None, bytes_per_value=2):
    """Plan a Monarch factorization meeting the declared target, or refuse.

    Tries geometries cheapest-storage first; returns the first whose
    exact recomputed relative Frobenius error meets the target and
    whose storage (header charged) is strictly below dense.  Raises
    ValueError (fail-closed) otherwise, reporting the best candidate.
    """
    _require_enabled(enabled)
    w, rows, cols = _validate_matrix(matrix)
    target = _validate_target(target_rel_error)
    bpv = _validate_bpv(bytes_per_value)
    dense_bytes = rows * cols * bpv
    limit = max(target, ZERO_TARGET_FLOOR) if target == 0.0 else target
    best = None  # (rel_error, geometry)
    for (p, q, s, t) in _geometries(rows, cols, geometries):
        left, right = _fit(w, p, q, s, t)
        err = _rel_error(w, _reconstruct((p, q, s, t, left, right)))
        if best is None or err < best[0]:
            best = (err, (p, q, s, t))
        stored = q * p * s + s * q * t
        storage = HEADER_BYTES + stored * bpv
        if err <= limit and storage < dense_bytes:
            return MonarchPlan(
                p=p, q=q, s=s, t=t, left=left, right=right,
                rows=rows, cols=cols, target_rel_error=target,
                rel_error=err, storage_bytes=storage,
                dense_bytes=dense_bytes, bytes_per_value=bpv)
    raise ValueError(
        "no Monarch geometry meets target %.6g with storage < dense; "
        "best candidate geometry (p,q,s,t)=%r exact rel_error=%.6g"
        % (target, best[1], best[0]))


def _validate_plan(plan):
    if not isinstance(plan, MonarchPlan):
        raise ValueError("plan must be a MonarchPlan from plan_monarch")
    p, q, s, t = plan.p, plan.q, plan.s, plan.t
    for v in (p, q, s, t):
        if isinstance(v, bool) or not isinstance(v, int) or v < 2:
            raise ValueError("plan geometry is invalid")
    if plan.rows != p * q or plan.cols != s * t:
        raise ValueError("plan shape does not match its geometry")
    try:
        if len(plan.left) != q or any(len(b) != p or any(len(r) != s for r in b)
                                       for b in plan.left):
            raise ValueError("plan left factor shape is invalid")
        if len(plan.right) != s or any(len(b) != q or any(len(r) != t for r in b)
                                        for b in plan.right):
            raise ValueError("plan right factor shape is invalid")
        for block in plan.left:
            for row in block:
                for v in row:
                    if not _is_number(v):
                        raise ValueError("plan left factor has non-finite entry")
        for block in plan.right:
            for row in block:
                for v in row:
                    if not _is_number(v):
                        raise ValueError("plan right factor has non-finite entry")
    except TypeError:
        raise ValueError("plan factors are malformed")
    return plan


def monarch_matvec(plan, x, *, enabled=False):
    """y = M x contracting R then L; never materializes the dense matrix."""
    _require_enabled(enabled)
    _validate_plan(plan)
    if not isinstance(x, (list, tuple)) or len(x) != plan.cols:
        raise ValueError("x must have length cols=%d" % plan.cols)
    xv = []
    for v in x:
        if not _is_number(v):
            raise ValueError("x entries must be finite numbers (no bool/NaN/inf)")
        xv.append(float(v))
    p, q, s, t = plan.p, plan.q, plan.s, plan.t
    # u[j1][r2] = sum_j2 R[j1][r2][j2] * x[j1*t + j2]
    u = [[sum(plan.right[j1][r2][j2] * xv[j1 * t + j2] for j2 in range(t))
          for r2 in range(q)] for j1 in range(s)]
    y = [0.0] * plan.rows
    for r1 in range(p):
        for r2 in range(q):
            y[r1 * q + r2] = sum(plan.left[r2][r1][j1] * u[j1][r2]
                                 for j1 in range(s))
    return tuple(y)


def reconstruct(plan, *, enabled=False):
    """Dense reconstruction.  Planner/test/certificate only -- not inference."""
    _require_enabled(enabled)
    _validate_plan(plan)
    return _reconstruct((plan.p, plan.q, plan.s, plan.t, plan.left, plan.right))


def verify_certificate(plan, matrix, *, enabled=False):
    """Recompute the exact rel. error from scratch; refuse any mismatch."""
    _require_enabled(enabled)
    _validate_plan(plan)
    w, rows, cols = _validate_matrix(matrix)
    if rows != plan.rows or cols != plan.cols:
        raise ValueError("matrix shape does not match plan")
    err = _rel_error(w, _reconstruct(
        (plan.p, plan.q, plan.s, plan.t, plan.left, plan.right)))
    if not _is_number(plan.rel_error) or abs(err - plan.rel_error) > 1e-9 * max(1.0, err):
        raise ValueError(
            "certificate mismatch: plan claims %.6g, recomputed %.6g"
            % (plan.rel_error if _is_number(plan.rel_error) else float("nan"), err))
    return err
