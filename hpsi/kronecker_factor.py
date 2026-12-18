"""Opt-in/shadow Kronecker-sum weight factorization for HPSI (night70).

A dense weight matrix W (m x n) with m = m1*m2 and n = n1*n2 is
approximated by a short sum of Kronecker products

    W ~= sum_k A_k (x) B_k,   A_k: m1 x n1,  B_k: m2 x n2.

The optimal terms (Eckart-Young) come from the SVD of the rearranged
matrix R[(i1,j1),(i2,j2)] = W[i1*m2+i2, j1*n2+j2]: each singular triple
gives one term, and the tail singular values give the *exact* Frobenius
error of any truncation.  Inference never materializes W: the matvec
uses (A (x) B) vec(X) = vec(B X A^T) on the reshaped input.

This is NOT the same model unless the error is zero; the certificate
covers exactly the matrix handed to the planner, nothing else.  No
quality/PPL/latency claim is made anywhere in this module.

Strictly opt-in: every public function requires ``enabled=True`` exactly
(the bool True, not a truthy value) and refuses otherwise.  Nothing in
the default path imports this module.  Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_DIM = 64            # m and n each
MAX_ENTRIES = 4096      # m * n
MAX_REARRANGED_DIM = 64  # both sides of the rearranged matrix R
# Declared on-disk metadata charged to the factorized side:
# 4 dims (m1,m2,n1,n2) as u16 + term count u16 + float-width tag u8 + pad.
METADATA_BYTES = 12
# Float floor: a tail relative error at/below this is numerical zero
# (exact planted structure leaves ~1e-16 residue, never literal 0.0).
# The certificate still reports the recomputed value, not the floor.
NUMERICAL_REL_FLOOR = 1e-12


class KroneckerRefused(ValueError):
    """Fail-closed refusal: bad input, unreachable target, or no benefit."""


def _require_enabled(enabled):
    if enabled is not True:
        raise KroneckerRefused("kronecker factorization is opt-in: pass enabled=True")


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _validate_matrix(W):
    if not isinstance(W, (list, tuple)) or not W:
        raise KroneckerRefused("W must be a non-empty list of rows")
    rows = []
    width = None
    for row in W:
        if not isinstance(row, (list, tuple)) or not row:
            raise KroneckerRefused("W rows must be non-empty lists")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise KroneckerRefused("W is ragged")
        if not all(_is_number(v) for v in row):
            raise KroneckerRefused("W entries must be finite numbers (no bool/NaN/inf)")
        rows.append([float(v) for v in row])
    m, n = len(rows), width
    if m > MAX_DIM or n > MAX_DIM or m * n > MAX_ENTRIES:
        raise KroneckerRefused(
            f"caps exceeded: m,n<={MAX_DIM}, m*n<={MAX_ENTRIES} (chunking is the caller's job)")
    return rows, m, n


def _validate_factor_dims(m, n, m1, n1):
    for name, v in (("m1", m1), ("n1", n1)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 2:
            raise KroneckerRefused(f"{name} must be an int >= 2")
    if m % m1 or n % n1:
        raise KroneckerRefused("m1 must divide m and n1 must divide n")
    m2, n2 = m // m1, n // n1
    if m2 < 2 or n2 < 2:
        raise KroneckerRefused("m2 and n2 must be >= 2 (non-trivial factorization)")
    if m1 * n1 > MAX_REARRANGED_DIM or m2 * n2 > MAX_REARRANGED_DIM:
        raise KroneckerRefused(
            f"rearranged dims capped at {MAX_REARRANGED_DIM} (exact planner, no silent approx)")
    return m2, n2


def _validate_float_bytes(float_bytes):
    if float_bytes not in (2, 4, 8) or isinstance(float_bytes, bool):
        raise KroneckerRefused("float_bytes must be 2, 4 or 8")
    return float_bytes


@dataclass(frozen=True)
class KroneckerPlan:
    m: int
    n: int
    m1: int
    m2: int
    n1: int
    n2: int
    terms: tuple          # tuple of (A, B); A: m1 x n1, B: m2 x n2 (tuples of tuples)
    singular_values: tuple  # all singular values of R, descending
    exact_rel_error: float  # ||W - approx||_F / ||W||_F (0 for zero W)
    dense_bytes: int
    factorized_bytes: int   # metadata charged

    @property
    def storage_ratio(self):
        return self.factorized_bytes / self.dense_bytes


def _one_sided_jacobi_svd(R):
    """SVD of R by one-sided Jacobi column orthogonalization.

    Returns (sigmas, U_cols, V) with R ~= sum_k sigma_k * u_k v_k^T,
    v_k the k-th column of V.  Working on R directly (not the Gram
    matrix R^T R, which squares the condition number and buries small
    singular values under ~sqrt(eps) noise) keeps tiny singular values
    accurate, which the exact-error certificate depends on.
    Deterministic: fixed sweep order and threshold.
    """
    rows = len(R)
    cols = len(R[0])
    if cols > rows:
        # Orthogonalize the smaller side: SVD(R^T) = U' S V'^T gives
        # SVD(R) = V' S U'^T.  Same singular values, far fewer pairs.
        Rt = [[R[r][c] for r in range(rows)] for c in range(cols)]
        sigmas, up_cols, Vp = _one_sided_jacobi_svd(Rt)
        u_cols = [[Vp[r][k] for r in range(rows)] for k in range(len(sigmas))]
        # Pad to cols entries: extra singular values are exactly zero.
        sigmas = sigmas + [0.0] * (cols - len(sigmas))
        u_cols = u_cols + [[0.0] * rows for _ in range(cols - len(u_cols))]
        V = [[up_cols[k][r] if k < len(up_cols) else 0.0
              for k in range(cols)] for r in range(cols)]
        return sigmas, u_cols, V
    a = [row[:] for row in R]
    v = [[1.0 if i == j else 0.0 for j in range(cols)] for i in range(cols)]
    for _ in range(100):
        rotated = False
        for p in range(cols - 1):
            for q in range(p + 1, cols):
                alpha = sum(a[r][p] ** 2 for r in range(rows))
                beta = sum(a[r][q] ** 2 for r in range(rows))
                gamma = sum(a[r][p] * a[r][q] for r in range(rows))
                if alpha == 0.0 or beta == 0.0:
                    continue
                if abs(gamma) <= 1e-14 * math.sqrt(alpha * beta):
                    continue
                rotated = True
                zeta = (beta - alpha) / (2.0 * gamma)
                t = math.copysign(1.0, zeta) / (abs(zeta) + math.sqrt(1.0 + zeta * zeta))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s_ = c * t
                for r in range(rows):
                    ap, aq = a[r][p], a[r][q]
                    a[r][p] = c * ap - s_ * aq
                    a[r][q] = s_ * ap + c * aq
                for r in range(cols):
                    vp, vq = v[r][p], v[r][q]
                    v[r][p] = c * vp - s_ * vq
                    v[r][q] = s_ * vp + c * vq
        if not rotated:
            break
    sigmas, u_cols = [], []
    for col in range(cols):
        sigma = math.sqrt(sum(a[r][col] ** 2 for r in range(rows)))
        sigmas.append(sigma)
        u_cols.append([a[r][col] / sigma if sigma else 0.0 for r in range(rows)])
    return sigmas, u_cols, v


def _rearrange(W, m1, m2, n1, n2):
    R = [[0.0] * (m2 * n2) for _ in range(m1 * n1)]
    for i1 in range(m1):
        for j1 in range(n1):
            rrow = R[i1 * n1 + j1]
            for i2 in range(m2):
                wrow = W[i1 * m2 + i2]
                base = i2 * n2
                for j2 in range(n2):
                    rrow[base + j2] = wrow[j1 * n2 + j2]
    return R


def storage_bytes(m, n, m1, n1, terms, float_bytes=2, *, enabled=False):
    """(dense_bytes, factorized_bytes) with metadata charged to factors."""
    _require_enabled(enabled)
    _validate_float_bytes(float_bytes)
    for name, v in (("m", m), ("n", n), ("m1", m1), ("n1", n1), ("terms", terms)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise KroneckerRefused(f"{name} must be a non-negative int")
    if m < 1 or n < 1 or m1 < 1 or n1 < 1 or m % m1 or n % n1:
        raise KroneckerRefused("invalid geometry")
    m2, n2 = m // m1, n // n1
    dense = m * n * float_bytes
    factorized = METADATA_BYTES + terms * (m1 * n1 + m2 * n2) * float_bytes
    return dense, factorized


def plan_kronecker(W, m1, n1, target_rel_error, max_terms=None,
                   float_bytes=2, *, enabled=False):
    """Plan the shortest Kronecker sum meeting ``target_rel_error`` exactly.

    Refuses (never silently degrades) when: opt-in missing, input invalid,
    ``max_terms`` cannot reach the target, or the factorized storage
    (metadata charged) is not strictly smaller than dense.
    """
    _require_enabled(enabled)
    _validate_float_bytes(float_bytes)
    if not _is_number(target_rel_error) or not (0.0 <= target_rel_error < 1.0):
        raise KroneckerRefused("target_rel_error must be a finite number in [0, 1)")
    if max_terms is not None and (
            not isinstance(max_terms, int) or isinstance(max_terms, bool) or max_terms < 0):
        raise KroneckerRefused("max_terms must be a non-negative int or None")
    rows, m, n = _validate_matrix(W)
    m2, n2 = _validate_factor_dims(m, n, m1, n1)

    norm_sq = sum(v * v for row in rows for v in row)
    dense, _ = storage_bytes(m, n, m1, n1, 0, float_bytes, enabled=True)
    if norm_sq == 0.0:
        _, fact = storage_bytes(m, n, m1, n1, 0, float_bytes, enabled=True)
        return KroneckerPlan(m, n, m1, m2, n1, n2, (), (), 0.0, dense, fact)

    R = _rearrange(rows, m1, m2, n1, n2)
    r_rows, r_cols = m1 * n1, m2 * n2
    raw_sigmas, u_cols, V = _one_sided_jacobi_svd(R)
    order = sorted(range(r_cols), key=lambda i: raw_sigmas[i], reverse=True)
    sigmas = tuple(raw_sigmas[i] for i in order)

    # Smallest k whose exact tail error meets the target.
    total = sum(s * s for s in sigmas)
    chosen = None
    tail = total
    for k in range(len(sigmas) + 1):
        if math.sqrt(max(tail, 0.0) / total) <= max(target_rel_error, NUMERICAL_REL_FLOOR):
            chosen = k
            break
        if k < len(sigmas):
            tail -= sigmas[k] * sigmas[k]
    if chosen is None:  # only reachable via float noise at target=0
        chosen = sum(1 for s in sigmas if s > 0.0)
        tail = sum(s * s for s in sigmas[chosen:])
    if max_terms is not None and chosen > max_terms:
        raise KroneckerRefused(
            f"target {target_rel_error} needs {chosen} terms > max_terms={max_terms}; refused")
    _, fact = storage_bytes(m, n, m1, n1, chosen, float_bytes, enabled=True)
    if fact >= dense:
        raise KroneckerRefused(
            f"no benefit: {chosen} terms cost {fact} B >= dense {dense} B; refused")

    terms = []
    for idx in order[:chosen]:
        sigma = raw_sigmas[idx]
        if sigma == 0.0:
            continue
        v_col = [V[r][idx] for r in range(r_cols)]
        u_col = u_cols[idx]
        root = math.sqrt(sigma)
        A = [[root * u_col[i1 * n1 + j1] for j1 in range(n1)] for i1 in range(m1)]
        B = [[root * v_col[i2 * n2 + j2] for j2 in range(n2)] for i2 in range(m2)]
        # Deterministic sign: largest-|entry| of A positive (flip both).
        flat = [v for row in A for v in row]
        pivot = max(flat, key=abs)
        if pivot < 0:
            A = [[-v for v in row] for row in A]
            B = [[-v for v in row] for row in B]
        terms.append((tuple(tuple(r) for r in A), tuple(tuple(r) for r in B)))

    exact_rel = math.sqrt(max(tail, 0.0) / total)
    return KroneckerPlan(m, n, m1, m2, n1, n2, tuple(terms), sigmas,
                         exact_rel, dense, fact)


def _validate_plan(plan):
    if not isinstance(plan, KroneckerPlan):
        raise KroneckerRefused("plan must be a KroneckerPlan from plan_kronecker")


def kronecker_matvec(plan, x, *, enabled=False):
    """approx(W) @ x without materializing W: sum_k vec(B_k X A_k^T)."""
    _require_enabled(enabled)
    _validate_plan(plan)
    if not isinstance(x, (list, tuple)) or len(x) != plan.n:
        raise KroneckerRefused(f"x must have length n={plan.n}")
    if not all(_is_number(v) for v in x):
        raise KroneckerRefused("x entries must be finite numbers (no bool/NaN/inf)")
    # X[j2][j1] = x[j1*n2 + j2]
    X = [[float(x[j1 * plan.n2 + j2]) for j1 in range(plan.n1)]
         for j2 in range(plan.n2)]
    Y = [[0.0] * plan.m1 for _ in range(plan.m2)]
    for A, B in plan.terms:
        # T = X A^T  (n2 x m1);  Y += B T  (m2 x m1)
        T = [[sum(X[j2][j1] * A[i1][j1] for j1 in range(plan.n1))
              for i1 in range(plan.m1)] for j2 in range(plan.n2)]
        for i2 in range(plan.m2):
            Brow, Yrow = B[i2], Y[i2]
            for i1 in range(plan.m1):
                Yrow[i1] += sum(Brow[j2] * T[j2][i1] for j2 in range(plan.n2))
    return [Y[i2][i1] for i1 in range(plan.m1) for i2 in range(plan.m2)]


def reconstruct(plan, *, enabled=False):
    """Materialize approx(W). Planner/test/certificate use ONLY; the
    inference path is kronecker_matvec and never calls this."""
    _require_enabled(enabled)
    _validate_plan(plan)
    out = [[0.0] * plan.n for _ in range(plan.m)]
    for A, B in plan.terms:
        for i1 in range(plan.m1):
            for j1 in range(plan.n1):
                a = A[i1][j1]
                if a == 0.0:
                    continue
                for i2 in range(plan.m2):
                    orow, Brow = out[i1 * plan.m2 + i2], B[i2]
                    base = j1 * plan.n2
                    for j2 in range(plan.n2):
                        orow[base + j2] += a * Brow[j2]
    return out


def verify_certificate(W, plan, ceiling, *, enabled=False):
    """Recompute ||W-approx||_F/||W||_F from scratch; refuse above ceiling.

    Returns the recomputed exact relative error.  This is the guard a
    caller runs before trusting a stored plan against a (possibly
    different) matrix: a mismatched W is refused, never approximated.
    """
    _require_enabled(enabled)
    _validate_plan(plan)
    if not _is_number(ceiling) or not (0.0 <= ceiling < 1.0):
        raise KroneckerRefused("ceiling must be a finite number in [0, 1)")
    rows, m, n = _validate_matrix(W)
    if (m, n) != (plan.m, plan.n):
        raise KroneckerRefused("W shape does not match plan")
    approx = reconstruct(plan, enabled=True)
    num = sum((rows[i][j] - approx[i][j]) ** 2 for i in range(m) for j in range(n))
    den = sum(v * v for row in rows for v in row)
    rel = 0.0 if den == 0.0 and num == 0.0 else math.sqrt(num / den) if den else math.inf
    if rel > ceiling:
        raise KroneckerRefused(
            f"certificate failed: exact rel error {rel:.6g} > ceiling {ceiling}")
    return rel
