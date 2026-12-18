"""Opt-in block-circulant weight factorization planner.

A dense weight matrix W (m x n) is partitioned into square b x b blocks.
Each block is replaced by the closest circulant matrix in Frobenius norm:
a circulant block is fully determined by one generator vector c of length
b, with entry (i, j) = c[(i - j) mod b], and the optimal c[d] is the mean
of the block entries on the cyclic diagonal i - j == d (mod b) -- the
orthogonal projection onto the circulant subspace, so no other circulant
block is closer. Storage is (m/b)*(n/b)*b = m*n/b values instead of m*n:
a b-fold reduction before metadata, at the price of the projection error.

`plan_block_circulant` tries candidate block sizes from largest (cheapest
storage) to smallest, recomputes the *exact* Frobenius error of each
candidate by reconstruction inside the planner, and fails closed: it
refuses when no candidate meets the declared target, or when the
factorized storage (header charged) is not strictly smaller than dense.
It never silently degrades the target.

`block_circulant_matvec` is the inference path: it applies each block as a
cyclic convolution with its generator and never materializes W -- access
without decompressing everything, which is the HPSI objective. (A native
kernel could use an FFT per block; this reference does the naive cyclic
convolution, so no latency claim is made.) `reconstruct` exists only for
the planner, tests and the certificate, and is labelled as such.
`verify_certificate` recomputes the error from scratch and refuses a
matrix that does not match the plan's claim.

Honest scope: with error > 0 this is not the same model. The certificate
covers exactly the matrix handed to the planner. Whether real weights are
close to block-circulant under some block size is an empirical question
not measured here (no model download in this slice).

Stdlib only. Every public function requires enabled=True exactly
(opt-in strict, fail-closed); nothing imports this module by default, so
default behaviour is unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_DIM = 64
MAX_ENTRIES = 4096
# Declared numerical floor for a zero target: exact structure still
# leaves float residue. The certificate reports the recomputed value,
# never the floor.
ZERO_TARGET_FLOOR = 1e-12
HEADER_BYTES = 16
_ALLOWED_BYTES_PER_VALUE = (1, 2, 4, 8)


@dataclass(frozen=True)
class BlockCirculantPlan:
    block_size: int
    # One flat generator tuple per block, row-major over the block grid;
    # block (bi, bj) entry (i, j) = generators[bi][bj][(i - j) % b].
    generators: tuple
    rows: int
    cols: int
    target_rel_error: float
    rel_error: float  # exact, recomputed in the planner
    storage_bytes: int
    dense_bytes: int
    bytes_per_value: int


def _require_enabled(enabled):
    if enabled is not True:
        raise ValueError("block-circulant factorization is opt-in: pass enabled=True")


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


def _validate_block_sizes(block_sizes, rows, cols):
    if block_sizes is None:
        g = math.gcd(rows, cols)
        cands = [b for b in range(2, g + 1) if rows % b == 0 and cols % b == 0]
        if not cands:
            raise ValueError(
                f"no block size >= 2 divides both {rows} and {cols}; "
                "block-circulant cannot tile this shape")
        return sorted(cands, reverse=True)
    if not isinstance(block_sizes, (list, tuple)) or not block_sizes:
        raise ValueError("block_sizes must be a non-empty tuple of ints")
    seen = set()
    for b in block_sizes:
        if not isinstance(b, int) or isinstance(b, bool) or b < 2:
            raise ValueError("block_sizes entries must be ints >= 2")
        if b in seen:
            raise ValueError("block_sizes must not contain duplicates")
        seen.add(b)
        if rows % b != 0 or cols % b != 0:
            raise ValueError(f"block size {b} does not divide both {rows} and {cols}")
    return sorted(seen, reverse=True)


def _project(w, rows, cols, b):
    """Frobenius-optimal circulant projection of each b x b block."""
    gens = []
    for bi in range(rows // b):
        row_gens = []
        for bj in range(cols // b):
            c = []
            for d in range(b):
                s = 0.0
                for i in range(b):
                    s += w[bi * b + i][bj * b + ((i - d) % b)]
                c.append(s / b)
            row_gens.append(tuple(c))
        gens.append(tuple(row_gens))
    return tuple(gens)


def _reconstruct_from(generators, rows, cols, b):
    out = [[0.0] * cols for _ in range(rows)]
    for bi in range(rows // b):
        for bj in range(cols // b):
            c = generators[bi][bj]
            for i in range(b):
                for j in range(b):
                    out[bi * b + i][bj * b + j] = c[(i - j) % b]
    return out


def _rel_error(w, approx, rows, cols):
    num = 0.0
    den = 0.0
    for i in range(rows):
        for j in range(cols):
            diff = w[i][j] - approx[i][j]
            num += diff * diff
            den += w[i][j] * w[i][j]
    if den == 0.0:
        return 0.0
    return math.sqrt(num / den)


def _storage_bytes(rows, cols, b, bytes_per_value):
    values = (rows // b) * (cols // b) * b  # == rows * cols // b
    return HEADER_BYTES + values * bytes_per_value


def plan_block_circulant(matrix, *, target_rel_error, block_sizes=None,
                         bytes_per_value=2, enabled=False):
    """Plan a block-circulant approximation meeting `target_rel_error`.

    Tries block sizes largest-first (cheapest storage first) and returns
    the first whose exact recomputed relative Frobenius error meets the
    target and whose storage is strictly smaller than dense. Raises
    ValueError (fail-closed) otherwise; never degrades the target.
    """
    _require_enabled(enabled)
    if not _is_number(target_rel_error) or not (0.0 <= target_rel_error < 1.0):
        raise ValueError("target_rel_error must be a finite number in [0, 1)")
    if bytes_per_value not in _ALLOWED_BYTES_PER_VALUE or isinstance(bytes_per_value, bool):
        raise ValueError(f"bytes_per_value must be one of {_ALLOWED_BYTES_PER_VALUE}")
    w, rows, cols = _validate_matrix(matrix)
    cands = _validate_block_sizes(block_sizes, rows, cols)
    dense = rows * cols * bytes_per_value
    threshold = max(float(target_rel_error), ZERO_TARGET_FLOOR)
    best = None
    for b in cands:
        gens = _project(w, rows, cols, b)
        err = _rel_error(w, _reconstruct_from(gens, rows, cols, b), rows, cols)
        storage = _storage_bytes(rows, cols, b, bytes_per_value)
        if best is None or err < best[1]:
            best = (b, err)
        if err <= threshold and storage < dense:
            return BlockCirculantPlan(
                block_size=b, generators=gens, rows=rows, cols=cols,
                target_rel_error=float(target_rel_error), rel_error=err,
                storage_bytes=storage, dense_bytes=dense,
                bytes_per_value=bytes_per_value)
    raise ValueError(
        f"no block-circulant candidate meets target {target_rel_error}: "
        f"best was block_size={best[0]} with exact rel_error={best[1]:.6g} "
        f"(candidates {cands}); refusing rather than degrading the target")


def _validate_plan(plan):
    if not isinstance(plan, BlockCirculantPlan):
        raise ValueError("plan must be a BlockCirculantPlan")
    b, rows, cols = plan.block_size, plan.rows, plan.cols
    if (not isinstance(b, int) or isinstance(b, bool) or b < 2
            or not isinstance(rows, int) or not isinstance(cols, int)
            or rows < b or cols < b or rows % b or cols % b
            or rows > MAX_DIM or cols > MAX_DIM):
        raise ValueError("plan geometry is invalid")
    gens = plan.generators
    if not isinstance(gens, tuple) or len(gens) != rows // b:
        raise ValueError("plan generators do not match its geometry")
    for row_gens in gens:
        if not isinstance(row_gens, tuple) or len(row_gens) != cols // b:
            raise ValueError("plan generators do not match its geometry")
        for c in row_gens:
            if not isinstance(c, tuple) or len(c) != b or not all(_is_number(v) for v in c):
                raise ValueError("plan generator entries must be finite numbers")
    return b, rows, cols


def block_circulant_matvec(plan, x, *, enabled=False):
    """Inference path: y = W_approx @ x via per-block cyclic convolution.

    Never materializes the dense matrix.
    """
    _require_enabled(enabled)
    b, rows, cols = _validate_plan(plan)
    if not isinstance(x, (list, tuple)) or len(x) != cols or not all(_is_number(v) for v in x):
        raise ValueError(f"x must be {cols} finite non-bool numbers")
    y = [0.0] * rows
    for bi in range(rows // b):
        for bj in range(cols // b):
            c = plan.generators[bi][bj]
            xb = x[bj * b:(bj + 1) * b]
            for i in range(b):
                s = 0.0
                for j in range(b):
                    s += c[(i - j) % b] * float(xb[j])
                y[bi * b + i] += s
    return y


def reconstruct(plan, *, enabled=False):
    """Dense reconstruction -- planner/test/certificate only, NOT inference."""
    _require_enabled(enabled)
    b, rows, cols = _validate_plan(plan)
    return _reconstruct_from(plan.generators, rows, cols, b)


def verify_certificate(plan, matrix, *, enabled=False):
    """Recompute the exact relative error; refuse a mismatched matrix."""
    _require_enabled(enabled)
    b, rows, cols = _validate_plan(plan)
    w, m_rows, m_cols = _validate_matrix(matrix)
    if (m_rows, m_cols) != (rows, cols):
        raise ValueError("matrix shape does not match the plan")
    err = _rel_error(w, _reconstruct_from(plan.generators, rows, cols, b), rows, cols)
    if abs(err - plan.rel_error) > 1e-9 + 1e-9 * plan.rel_error:
        raise ValueError(
            f"certificate mismatch: plan claims rel_error={plan.rel_error:.6g}, "
            f"recomputed {err:.6g} for this matrix")
    return err
