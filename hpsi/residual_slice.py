"""Opt-in residual-stream slicing planner with an exact energy certificate.

Idea (SliceGPT-style, planner/certificate only): the residual stream of a
transformer lives in R^hidden, but calibration activations may concentrate
their energy in a much smaller subspace.  Rotating the residual stream by
an orthogonal basis Q (counter-rotating every matrix that reads/writes the
stream, which is the caller's job and NOT done here) and keeping only the
top-d coordinates shrinks every residual-touching matrix linearly in d.

This module only *plans* and *certifies*: given calibration activations it
computes the eigendecomposition of the uncentered second-moment matrix
X^T X / n (cyclic Jacobi, stdlib only), picks the smallest d whose retained
energy fraction meets the declared target, and reports certificates that are
computed directly from the data, not estimated:

- retained energy fraction  ||X Q_d||_F^2 / ||X||_F^2
- relative Frobenius reconstruction error of X from its projection
- worst per-token relative RMS deviation between x and its reconstruction
  (RMSNorm reads the RMS, so this is the quantity slicing perturbs)

Honest boundaries: this is not the same model.  Discarded coordinates are
gone; the certificate covers the calibration activations only, and a
distribution shift into the discarded subspace is refused by
``assert_eval_energy`` rather than silently absorbed.  RMSNorm gain folding
and counter-rotation of weights are prerequisites the caller must handle;
nothing here touches a real model, downloads anything, or claims quality,
perplexity, latency, or any specific model's behaviour.

Strict opt-in: every public function refuses unless ``enabled is True``.
Fail-closed: invalid input raises ``ResidualSliceError`` with no partial
result.  Nothing imports this module by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_TOKENS = 4096
MAX_HIDDEN = 256
_JACOBI_TOL = 1e-12
_JACOBI_MAX_SWEEPS = 100


class ResidualSliceError(ValueError):
    """Raised for any refusal: opt-in missing, invalid input, unreachable target."""


@dataclass(frozen=True)
class ResidualSlicePlan:
    hidden: int
    dim: int
    # components[i] is the i-th kept basis vector, length `hidden`, unit norm.
    components: tuple[tuple[float, ...], ...]
    eigenvalues: tuple[float, ...]  # all eigenvalues, descending
    retained_energy: float  # fraction in [0, 1], computed from the data
    rel_frobenius_error: float  # ||X - X Q_d Q_d^T||_F / ||X||_F
    max_token_rms_rel_deviation: float
    calibration_tokens: int


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise ResidualSliceError("residual slicing is opt-in: pass enabled=True")


def _validate_activations(activations: object) -> list[list[float]]:
    if isinstance(activations, (str, bytes)) or not hasattr(activations, "__iter__"):
        raise ResidualSliceError("activations must be a sequence of rows")
    rows: list[list[float]] = []
    hidden = None
    for row in activations:  # type: ignore[union-attr]
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise ResidualSliceError("each activation row must be a sequence of numbers")
        vals: list[float] = []
        for v in row:  # type: ignore[union-attr]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ResidualSliceError("activation values must be real numbers, not bool")
            fv = float(v)
            if not math.isfinite(fv):
                raise ResidualSliceError("activation values must be finite")
            vals.append(fv)
        if hidden is None:
            hidden = len(vals)
            if hidden == 0 or hidden > MAX_HIDDEN:
                raise ResidualSliceError(f"hidden size must be in 1..{MAX_HIDDEN}")
        elif len(vals) != hidden:
            raise ResidualSliceError("activation rows must all have the same length")
        rows.append(vals)
        if len(rows) > MAX_TOKENS:
            raise ResidualSliceError(f"at most {MAX_TOKENS} calibration tokens per call")
    if len(rows) < 2:
        raise ResidualSliceError("need at least 2 calibration tokens")
    return rows


def _jacobi_eigh(matrix: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Eigendecomposition of a symmetric matrix via cyclic Jacobi rotations.

    Returns (eigenvalues, eigenvectors) where eigenvectors[i] is the unit
    eigenvector for eigenvalues[i] (unsorted).  Deterministic.
    """
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    scale = math.sqrt(sum(a[i][j] ** 2 for i in range(n) for j in range(n))) or 1.0
    for _ in range(_JACOBI_MAX_SWEEPS):
        off = math.sqrt(sum(a[p][q] ** 2 for p in range(n) for q in range(p + 1, n)))
        if off <= _JACOBI_TOL * scale:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) <= 1e-15 * scale:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = math.copysign(1.0, tau) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = a[p][k] = c * akp - s * akq
                    a[k][q] = a[q][k] = s * akp + c * akq
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * vkq
                    v[k][q] = s * vkp + c * vkq
    else:
        raise ResidualSliceError("Jacobi eigendecomposition did not converge")
    eigenvalues = [a[i][i] for i in range(n)]
    eigenvectors = [[v[k][i] for k in range(n)] for i in range(n)]
    return eigenvalues, eigenvectors


def plan_residual_slice(
    activations,
    target_retained_energy: float,
    max_dim: int | None = None,
    *,
    enabled: bool = False,
) -> ResidualSlicePlan:
    """Pick the smallest sliced dimension meeting the retained-energy target.

    Refuses (rather than silently under-delivering) when ``max_dim`` makes
    the target unreachable, when the calibration energy is zero, or on any
    invalid input.
    """
    _require_enabled(enabled)
    if isinstance(target_retained_energy, bool) or not isinstance(
        target_retained_energy, (int, float)
    ):
        raise ResidualSliceError("target_retained_energy must be a number in (0, 1]")
    target = float(target_retained_energy)
    if not math.isfinite(target) or not (0.0 < target <= 1.0):
        raise ResidualSliceError("target_retained_energy must be in (0, 1]")
    rows = _validate_activations(activations)
    hidden = len(rows[0])
    if max_dim is not None:
        if isinstance(max_dim, bool) or not isinstance(max_dim, int):
            raise ResidualSliceError("max_dim must be an int")
        if not (1 <= max_dim <= hidden):
            raise ResidualSliceError("max_dim must be in 1..hidden")

    total_energy = sum(v * v for row in rows for v in row)
    if total_energy <= 0.0:
        raise ResidualSliceError("calibration activations have zero energy")

    # Uncentered second-moment matrix (energy, not centered variance: the
    # reconstruction and the RMS both see the uncentered signal).
    n = len(rows)
    moment = [[0.0] * hidden for _ in range(hidden)]
    for row in rows:
        for i in range(hidden):
            ri = row[i]
            if ri == 0.0:
                continue
            mi = moment[i]
            for j in range(i, hidden):
                mi[j] += ri * row[j]
    for i in range(hidden):
        for j in range(i, hidden):
            moment[i][j] /= n
            moment[j][i] = moment[i][j]

    eigenvalues, eigenvectors = _jacobi_eigh(moment)
    order = sorted(range(hidden), key=lambda i: (-eigenvalues[i], i))
    sorted_eigs = tuple(max(eigenvalues[i], 0.0) for i in order)
    eig_total = sum(sorted_eigs)
    if eig_total <= 0.0:
        raise ResidualSliceError("calibration activations have zero energy")

    cumulative = 0.0
    dim = hidden
    for idx, ev in enumerate(sorted_eigs, start=1):
        cumulative += ev
        if cumulative / eig_total >= target:
            dim = idx
            break
    if max_dim is not None and dim > max_dim:
        raise ResidualSliceError(
            f"target retained energy {target} needs dim {dim} > max_dim {max_dim}; refusing"
        )

    components: list[tuple[float, ...]] = []
    for i in order[:dim]:
        vec = eigenvectors[i][:]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            raise ResidualSliceError("degenerate eigenvector")
        vec = [v / norm for v in vec]
        # Deterministic sign: largest-magnitude entry positive.
        pivot = max(range(hidden), key=lambda k: abs(vec[k]))
        if vec[pivot] < 0:
            vec = [-v for v in vec]
        components.append(tuple(vec))

    # Certificates computed directly from the data.
    kept_energy = 0.0
    residual_energy = 0.0
    max_rms_dev = 0.0
    for row in rows:
        coeffs = [sum(row[k] * comp[k] for k in range(hidden)) for comp in components]
        kept_energy += sum(c * c for c in coeffs)
        row_energy = sum(v * v for v in row)
        resid = row_energy - sum(c * c for c in coeffs)
        residual_energy += max(resid, 0.0)
        if row_energy > 0.0:
            rms_full = math.sqrt(row_energy / hidden)
            rms_recon = math.sqrt(max(row_energy - max(resid, 0.0), 0.0) / hidden)
            max_rms_dev = max(max_rms_dev, abs(rms_full - rms_recon) / rms_full)

    return ResidualSlicePlan(
        hidden=hidden,
        dim=dim,
        components=tuple(components),
        eigenvalues=sorted_eigs,
        retained_energy=kept_energy / total_energy,
        rel_frobenius_error=math.sqrt(residual_energy / total_energy),
        max_token_rms_rel_deviation=max_rms_dev,
        calibration_tokens=n,
    )


def _validate_plan(plan: object) -> ResidualSlicePlan:
    if not isinstance(plan, ResidualSlicePlan):
        raise ResidualSliceError("plan must be a ResidualSlicePlan")
    if plan.dim != len(plan.components) or not (1 <= plan.dim <= plan.hidden):
        raise ResidualSliceError("plan is inconsistent")
    for comp in plan.components:
        if len(comp) != plan.hidden or not all(math.isfinite(v) for v in comp):
            raise ResidualSliceError("plan component is inconsistent")
    return plan


def _validate_vector(vec, length: int, what: str) -> list[float]:
    if isinstance(vec, (str, bytes)) or not hasattr(vec, "__iter__"):
        raise ResidualSliceError(f"{what} must be a sequence of numbers")
    vals: list[float] = []
    for v in vec:  # type: ignore[union-attr]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            raise ResidualSliceError(f"{what} values must be finite real numbers, not bool")
        vals.append(float(v))
    if len(vals) != length:
        raise ResidualSliceError(f"{what} must have length {length}")
    return vals


def project(plan: ResidualSlicePlan, x, *, enabled: bool = False) -> tuple[float, ...]:
    """Project a residual vector into the sliced coordinates."""
    _require_enabled(enabled)
    plan = _validate_plan(plan)
    vals = _validate_vector(x, plan.hidden, "x")
    return tuple(sum(vals[k] * comp[k] for k in range(plan.hidden)) for comp in plan.components)


def reconstruct(plan: ResidualSlicePlan, y, *, enabled: bool = False) -> tuple[float, ...]:
    """Map sliced coordinates back to the full residual space (approximation)."""
    _require_enabled(enabled)
    plan = _validate_plan(plan)
    vals = _validate_vector(y, plan.dim, "y")
    return tuple(
        sum(vals[i] * plan.components[i][k] for i in range(plan.dim))
        for k in range(plan.hidden)
    )


def retained_energy_on(plan: ResidualSlicePlan, activations, *, enabled: bool = False) -> float:
    """Fraction of eval activation energy inside the kept subspace."""
    _require_enabled(enabled)
    plan = _validate_plan(plan)
    rows = _validate_activations(activations)
    if len(rows[0]) != plan.hidden:
        raise ResidualSliceError("eval hidden size does not match plan")
    total = sum(v * v for row in rows for v in row)
    if total <= 0.0:
        raise ResidualSliceError("eval activations have zero energy")
    kept = 0.0
    for row in rows:
        for comp in plan.components:
            c = sum(row[k] * comp[k] for k in range(plan.hidden))
            kept += c * c
    return kept / total


def assert_eval_energy(
    plan: ResidualSlicePlan,
    activations,
    min_retained_energy: float,
    *,
    enabled: bool = False,
) -> float:
    """Domain-shift guard: refuse a plan whose live retained energy collapsed."""
    _require_enabled(enabled)
    if isinstance(min_retained_energy, bool) or not isinstance(
        min_retained_energy, (int, float)
    ):
        raise ResidualSliceError("min_retained_energy must be a number in (0, 1]")
    floor = float(min_retained_energy)
    if not math.isfinite(floor) or not (0.0 < floor <= 1.0):
        raise ResidualSliceError("min_retained_energy must be in (0, 1]")
    retained = retained_energy_on(plan, activations, enabled=True)
    if retained < floor:
        raise ResidualSliceError(
            f"eval retained energy {retained:.6f} below floor {floor}; refusing sliced plan"
        )
    return retained


def storage_bytes(
    *,
    hidden: int,
    dim: int,
    linear_params_per_dim: int,
    quadratic_coeff: int = 0,
    fixed_params: int = 0,
    bytes_per_param: int = 2,
    enabled: bool = False,
) -> dict:
    """Accounting only: bytes before/after slicing, from caller-declared geometry.

    ``linear_params_per_dim`` counts parameters proportional to the residual
    dimension (every matrix row/column touching the stream, summed over
    layers, embedding and lm_head).  ``quadratic_coeff`` covers any
    dim x dim terms; ``fixed_params`` is everything slicing cannot shrink.
    The basis matrix itself (hidden x dim) is charged to the sliced side.
    """
    _require_enabled(enabled)
    for name, val in (
        ("hidden", hidden),
        ("dim", dim),
        ("linear_params_per_dim", linear_params_per_dim),
        ("quadratic_coeff", quadratic_coeff),
        ("fixed_params", fixed_params),
        ("bytes_per_param", bytes_per_param),
    ):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ResidualSliceError(f"{name} must be an int")
    if hidden < 1 or not (1 <= dim <= hidden):
        raise ResidualSliceError("need 1 <= dim <= hidden")
    if linear_params_per_dim < 0 or quadratic_coeff < 0 or fixed_params < 0:
        raise ResidualSliceError("parameter counts must be >= 0")
    if bytes_per_param < 1:
        raise ResidualSliceError("bytes_per_param must be >= 1")
    before_params = linear_params_per_dim * hidden + quadratic_coeff * hidden * hidden + fixed_params
    basis_params = hidden * dim
    after_params = (
        linear_params_per_dim * dim + quadratic_coeff * dim * dim + fixed_params + basis_params
    )
    return {
        "before_bytes": before_params * bytes_per_param,
        "after_bytes": after_params * bytes_per_param,
        "basis_bytes": basis_params * bytes_per_param,
        "ratio": (after_params / before_params) if before_params else 1.0,
    }
