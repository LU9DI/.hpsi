"""Opt-in GaLore-style low-rank gradient projection (stdlib only).

Idea: during full-parameter fine-tuning, Adam keeps two fp32 states
(m, v) per weight: 8 bytes/weight of optimizer state.  If the gradient
G (m x n) is projected onto its top-r right singular subspace
P (n x r, orthonormal columns), the optimizer can run on the small
projected gradient R = G @ P (m x r) and back-project the update
R_tilde @ P^T.  Persistent optimizer state drops from 2*m*n fp32 to
2*m*r fp32 plus the projector P itself (counted here as fp16).

This is NOT LoRA (weights stay full-rank and trainable; only the
optimizer state lives in the subspace), NOT weight compression (the
checkpoint does not shrink), and NOT a claim about training quality:
Adam is elementwise-nonlinear, so a projected Adam step is not equal
to a full Adam step, and a stale subspace captures nothing once the
gradient rotates out of it.  Both negatives are measured in the
benchmark, not hidden.

The subspace is computed exactly (for the small matrices this staging
slice accepts) via a Jacobi eigendecomposition of G^T G -- no random
sketching, deterministic.  Dimensions are capped; this is a reference
implementation, not a training loop.

Strict opt-in (``enabled=True`` exactly; ``1`` does not count) and
fail-closed everywhere: ragged/bool/NaN/inf input, bad rank, oversized
matrices, non-orthonormal or corrupt projector entries all raise
``GaLoreError`` with no partial result.  Nothing imports this module
by default; default behaviour is unchanged.  downloaded_bytes=0.
"""

from __future__ import annotations

import math

__all__ = [
    "GaLoreError",
    "compute_projector",
    "project_gradient",
    "back_project",
    "capture_ratio",
    "adam_state_bytes",
    "projector_to_entry",
    "projector_from_entry",
]

_MAX_DIM = 256
_ORTHO_TOL = 1e-6


class GaLoreError(ValueError):
    """Raised on any invalid input; no partial result is returned."""


def _check_enabled(enabled):
    if enabled is not True:
        raise GaLoreError("opt-in required: enabled=True exactly")


def _validate_matrix(mat, name):
    if not isinstance(mat, (list, tuple)) or len(mat) == 0:
        raise GaLoreError(f"{name}: non-empty list of rows required")
    if len(mat) > _MAX_DIM:
        raise GaLoreError(f"{name}: rows > {_MAX_DIM} cap (reference impl)")
    rows = []
    width = None
    for row in mat:
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise GaLoreError(f"{name}: rows must be non-empty lists")
        if width is None:
            width = len(row)
            if width > _MAX_DIM:
                raise GaLoreError(f"{name}: cols > {_MAX_DIM} cap")
        elif len(row) != width:
            raise GaLoreError(f"{name}: ragged matrix")
        out = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise GaLoreError(f"{name}: numeric entries only, no bool")
            fv = float(v)
            if not math.isfinite(fv):
                raise GaLoreError(f"{name}: NaN/inf not allowed")
            out.append(fv)
        rows.append(out)
    return rows


def _jacobi_eigh(a_in):
    """Eigendecomposition of a symmetric matrix via cyclic Jacobi.

    Returns (eigenvalues, eigenvectors-as-columns) unsorted.
    Deterministic; converges quadratically for these small sizes.
    """
    n = len(a_in)
    a = [row[:] for row in a_in]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _sweep in range(100):
        off = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n) if i != j))
        if off < 1e-13:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                theta = 0.5 * math.atan2(2.0 * a[p][q], a[q][q] - a[p][p])
                c, s = math.cos(theta), math.sin(theta)
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * aqk
                    a[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    return [a[i][i] for i in range(n)], v


def compute_projector(gradient, rank, *, enabled=False):
    """Top-``rank`` right singular subspace P (n x r) of gradient G.

    Returns (P, capture) where capture = fraction of ||G||_F^2 inside
    the subspace (sum of top-r eigenvalues of G^T G / total).  A zero
    gradient has capture 0.0 by definition here (nothing to capture);
    P is then the first ``rank`` coordinate axes, still orthonormal.
    """
    _check_enabled(enabled)
    g = _validate_matrix(gradient, "gradient")
    m, n = len(g), len(g[0])
    if isinstance(rank, bool) or not isinstance(rank, int):
        raise GaLoreError("rank: int required")
    if not 1 <= rank < min(m, n):
        raise GaLoreError("rank: need 1 <= rank < min(m, n); else no saving")
    # Gram matrix G^T G (n x n, symmetric PSD).
    gram = [[sum(g[k][i] * g[k][j] for k in range(m)) for j in range(n)]
            for i in range(n)]
    eigvals, eigvecs = _jacobi_eigh(gram)
    order = sorted(range(n), key=lambda i: eigvals[i], reverse=True)
    total = sum(max(ev, 0.0) for ev in eigvals)
    top = sum(max(eigvals[i], 0.0) for i in order[:rank])
    capture = (top / total) if total > 0.0 else 0.0
    # Canonical sign per column (largest-|entry| positive) for determinism.
    p = [[0.0] * rank for _ in range(n)]
    for col, idx in enumerate(order[:rank]):
        vec = [eigvecs[row][idx] for row in range(n)]
        pivot = max(range(n), key=lambda i: abs(vec[i]))
        if vec[pivot] < 0:
            vec = [-x for x in vec]
        for row in range(n):
            p[row][col] = vec[row]
    return p, capture


def _validate_projector(p):
    p = _validate_matrix(p, "projector")
    n, r = len(p), len(p[0])
    if r >= n:
        raise GaLoreError("projector: rank must be < n")
    for i in range(r):
        for j in range(r):
            dot = sum(p[k][i] * p[k][j] for k in range(n))
            want = 1.0 if i == j else 0.0
            if abs(dot - want) > _ORTHO_TOL:
                raise GaLoreError("projector: columns not orthonormal")
    return p


def project_gradient(gradient, projector, *, enabled=False):
    """R = G @ P  (m x r): the only thing the optimizer state sees."""
    _check_enabled(enabled)
    g = _validate_matrix(gradient, "gradient")
    p = _validate_projector(projector)
    if len(g[0]) != len(p):
        raise GaLoreError("shape: gradient cols != projector rows")
    r = len(p[0])
    return [[sum(g[i][k] * p[k][j] for k in range(len(p))) for j in range(r)]
            for i in range(len(g))]


def back_project(projected_update, projector, *, enabled=False):
    """Full-shape update = R_tilde @ P^T  (m x n), rank <= r by construction."""
    _check_enabled(enabled)
    ru = _validate_matrix(projected_update, "projected_update")
    p = _validate_projector(projector)
    if len(ru[0]) != len(p[0]):
        raise GaLoreError("shape: update cols != projector rank")
    n, r = len(p), len(p[0])
    return [[sum(ru[i][k] * p[j][k] for k in range(r)) for j in range(n)]
            for i in range(len(ru))]


def capture_ratio(gradient, projector, *, enabled=False):
    """||G P||_F^2 / ||G||_F^2 for an existing (possibly stale) projector."""
    _check_enabled(enabled)
    g = _validate_matrix(gradient, "gradient")
    total = sum(v * v for row in g for v in row)
    if total == 0.0:
        # Still validate the projector shape/orthonormality (fail-closed).
        _validate_projector(projector)
        if len(g[0]) != len(projector):
            raise GaLoreError("shape: gradient cols != projector rows")
        return 0.0
    r_mat = project_gradient(g, projector, enabled=True)
    kept = sum(v * v for row in r_mat for v in row)
    return kept / total


def adam_state_bytes(m, n, rank, *, enabled=False):
    """Persistent Adam-state accounting, formula only (no allocation).

    full:      2 states * m*n * 4 B (fp32)
    projected: 2 states * m*rank * 4 B + projector n*rank * 2 B (fp16)
    Weights, transient full gradient and activations are NOT counted
    and NOT reduced by this technique.
    """
    _check_enabled(enabled)
    for name, val in (("m", m), ("n", n), ("rank", rank)):
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise GaLoreError(f"{name}: positive int required")
    if rank >= min(m, n):
        raise GaLoreError("rank: need rank < min(m, n); else no saving")
    full = 2 * m * n * 4
    projected = 2 * m * rank * 4 + n * rank * 2
    return {"full_bytes": full, "projected_bytes": projected,
            "ratio": full / projected, "downloaded_bytes": 0}


def projector_to_entry(projector, *, enabled=False):
    _check_enabled(enabled)
    p = _validate_projector(projector)
    return {"kind": "galore_projector_v1", "n": len(p), "rank": len(p[0]),
            "p": p, "downloaded_bytes": 0}


def projector_from_entry(entry, *, enabled=False):
    _check_enabled(enabled)
    if not isinstance(entry, dict):
        raise GaLoreError("entry: dict required")
    if set(entry) != {"kind", "n", "rank", "p", "downloaded_bytes"}:
        raise GaLoreError("entry: exact keys required, no extras/missing")
    if entry["kind"] != "galore_projector_v1":
        raise GaLoreError("entry: unknown kind")
    if entry["downloaded_bytes"] != 0 or isinstance(entry["downloaded_bytes"], bool):
        raise GaLoreError("entry: downloaded_bytes must be 0")
    p = _validate_projector(entry["p"])
    if entry["n"] != len(p) or entry["rank"] != len(p[0]):
        raise GaLoreError("entry: n/rank disagree with projector shape")
    return p
