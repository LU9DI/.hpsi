"""Opt-in structured MLP width pruning with an exact output-error certificate.

Idea (FLAP / LLM-Pruner style, planner + exact slicing only): in a SwiGLU
MLP block

    h = silu(gate @ x) * (up @ x)        # length `intermediate`
    y = down @ h                          # length `hidden`

the three matrices cost ``3 * hidden * intermediate`` parameters, and the
intermediate axis is typically several times wider than ``hidden``, so this
block is the largest single chunk of a dense transformer layer.  Permanently
removing intermediate neuron ``j`` removes row ``j`` of ``gate`` and ``up``
and column ``j`` of ``down`` together -- a structured cut that shrinks all
three matrices at once and needs no sparsity metadata at run time beyond the
kept-index list (which the storage accounting charges for).

This module ranks neurons by an activation-aware importance score

    score_j = RMS_t(h_tj) * ||down[:, j]||_2

(the RMS size of neuron ``j``'s contribution to the output, ignoring
correlations between neurons), then walks the ranking from most to least
important and picks the smallest prefix whose *exact* relative Frobenius
output error on the calibration activations,

    ||Y_full - Y_kept||_F / ||Y_full||_F,

meets the caller's declared target.  The certificate is recomputed from the
data, not estimated from the scores: scores only order the search, the
reported error is the true error of the kept set on the calibration set.
If a caller-imposed ``max_keep`` cap makes the target unreachable, the plan
is refused instead of silently delivering a larger error.

Honest boundaries: this is not the same model.  Pruned neurons are gone; the
certificate covers the calibration activations only, and a distribution
shift that wakes pruned neurons up is refused by ``assert_eval_error``
rather than silently absorbed.  No fine-tuning / recovery training is done
here, nothing touches a real model, downloads anything, or claims quality,
perplexity, latency, or any specific model's behaviour.

Strict opt-in: every public function refuses unless ``enabled is True``.
Fail-closed: invalid input raises ``MlpWidthPruneError`` with no partial
result.  Nothing imports this module by default.  Stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_TOKENS = 1024
MAX_HIDDEN = 128
MAX_INTERMEDIATE = 512
# Bound the exact-certificate work (tokens * hidden * intermediate) so a
# single call stays a small local computation; larger jobs must be chunked
# by the caller, never silently approximated here.
MAX_WORK = 4_000_000


class MlpWidthPruneError(ValueError):
    """Raised for any refusal: opt-in missing, invalid input, unreachable target."""


@dataclass(frozen=True)
class MlpWidthPlan:
    hidden: int
    intermediate: int
    keep: tuple[int, ...]  # kept neuron indices, ascending (for slicing)
    ranking: tuple[int, ...]  # all neuron indices, most important first
    scores: tuple[float, ...]  # importance score per neuron, original order
    target_max_rel_error: float
    calibration_rel_frobenius_error: float  # exact, from the data
    calibration_max_token_rel_error: float  # exact; may be inf (see module doc)
    calibration_tokens: int

    @property
    def keep_count(self) -> int:
        return len(self.keep)

    @property
    def keep_fraction(self) -> float:
        return len(self.keep) / self.intermediate


@dataclass(frozen=True)
class StorageAccounting:
    dense_bytes: int
    pruned_bytes: int
    index_bytes_total: int  # kept-index lists, charged to the pruned side
    ratio: float  # pruned / dense


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise MlpWidthPruneError("MLP width pruning is opt-in: pass enabled=True")


def _validate_matrix(matrix: object, name: str) -> list[list[float]]:
    if isinstance(matrix, (str, bytes)) or not hasattr(matrix, "__iter__"):
        raise MlpWidthPruneError(f"{name} must be a sequence of rows")
    rows: list[list[float]] = []
    width = None
    for row in matrix:  # type: ignore[union-attr]
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise MlpWidthPruneError(f"each {name} row must be a sequence of numbers")
        vals: list[float] = []
        for v in row:  # type: ignore[union-attr]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise MlpWidthPruneError(f"{name} values must be real numbers, not bool")
            fv = float(v)
            if not math.isfinite(fv):
                raise MlpWidthPruneError(f"{name} values must be finite")
            vals.append(fv)
        if width is None:
            width = len(vals)
            if width == 0:
                raise MlpWidthPruneError(f"{name} rows must be non-empty")
        elif len(vals) != width:
            raise MlpWidthPruneError(f"{name} rows must all have the same length")
        rows.append(vals)
    if not rows:
        raise MlpWidthPruneError(f"{name} must have at least one row")
    return rows


def _validate_block(
    gate: object, up: object, down: object
) -> tuple[list[list[float]], list[list[float]], list[list[float]], int, int]:
    g = _validate_matrix(gate, "gate")
    u = _validate_matrix(up, "up")
    d = _validate_matrix(down, "down")
    intermediate = len(g)
    hidden = len(g[0])
    if len(u) != intermediate or len(u[0]) != hidden:
        raise MlpWidthPruneError("gate and up must have identical shape (intermediate x hidden)")
    if len(d) != hidden or len(d[0]) != intermediate:
        raise MlpWidthPruneError("down must have shape (hidden x intermediate)")
    if hidden > MAX_HIDDEN:
        raise MlpWidthPruneError(f"hidden size must be <= {MAX_HIDDEN}")
    if intermediate > MAX_INTERMEDIATE:
        raise MlpWidthPruneError(f"intermediate size must be <= {MAX_INTERMEDIATE}")
    return g, u, d, hidden, intermediate


def _validate_activations(activations: object, hidden: int) -> list[list[float]]:
    rows = _validate_matrix(activations, "activations")
    if len(rows[0]) != hidden:
        raise MlpWidthPruneError("activation rows must have length hidden")
    if len(rows) > MAX_TOKENS:
        raise MlpWidthPruneError(f"at most {MAX_TOKENS} tokens per call")
    return rows


def _check_work(tokens: int, hidden: int, intermediate: int) -> None:
    if tokens * hidden * intermediate > MAX_WORK:
        raise MlpWidthPruneError(
            "exact-certificate work budget exceeded "
            f"(tokens*hidden*intermediate > {MAX_WORK}); chunk the call"
        )


def _silu(x: float) -> float:
    if x >= 0.0:
        return x / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return x * ex / (1.0 + ex)


def _hidden_activations(
    g: list[list[float]], u: list[list[float]], rows: list[list[float]]
) -> list[list[float]]:
    """h[t][j] = silu(gate_j . x_t) * (up_j . x_t)."""
    out: list[list[float]] = []
    for x in rows:
        h_row = []
        for gj, uj in zip(g, u):
            a = sum(w * v for w, v in zip(gj, x))
            b = sum(w * v for w, v in zip(uj, x))
            h_row.append(_silu(a) * b)
        out.append(h_row)
    return out


def _output(
    d: list[list[float]], h: list[list[float]], keep: set[int] | None
) -> list[list[float]]:
    """y[t][i] = sum_{j in keep} down[i][j] * h[t][j] (keep=None means all)."""
    hidden = len(d)
    out: list[list[float]] = []
    for h_row in h:
        y = [0.0] * hidden
        for j, hj in enumerate(h_row):
            if hj == 0.0 or (keep is not None and j not in keep):
                continue
            for i in range(hidden):
                y[i] += d[i][j] * hj
        out.append(y)
    return out


def _rel_frobenius_error(full: list[list[float]], approx: list[list[float]]) -> float:
    num = sum((a - b) ** 2 for rf, ra in zip(full, approx) for a, b in zip(rf, ra))
    den = sum(a * a for rf in full for a in rf)
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return math.sqrt(num / den)


def _validate_target(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MlpWidthPruneError(f"{name} must be a real number, not bool")
    fv = float(value)
    if not math.isfinite(fv) or not (0.0 <= fv < 1.0):
        raise MlpWidthPruneError(f"{name} must be in [0, 1)")
    return fv


def plan_mlp_width_prune(
    gate: object,
    up: object,
    down: object,
    activations: object,
    *,
    max_rel_error: float,
    max_keep: int | None = None,
    enabled: bool = False,
) -> MlpWidthPlan:
    """Plan a structured width cut with an exact calibration certificate.

    Picks the smallest prefix of the importance ranking whose exact relative
    Frobenius output error on ``activations`` is <= ``max_rel_error``.
    Refuses (fail-closed) if ``max_keep`` makes that unreachable, if the
    calibration output is identically zero (nothing to certify against), or
    on any invalid input.
    """
    _require_enabled(enabled)
    target = _validate_target(max_rel_error, "max_rel_error")
    g, u, d, hidden, intermediate = _validate_block(gate, up, down)
    rows = _validate_activations(activations, hidden)
    if max_keep is not None:
        if isinstance(max_keep, bool) or not isinstance(max_keep, int):
            raise MlpWidthPruneError("max_keep must be an int or None")
        if not (0 <= max_keep <= intermediate):
            raise MlpWidthPruneError("max_keep must be in [0, intermediate]")
    _check_work(len(rows), hidden, intermediate)

    h = _hidden_activations(g, u, rows)
    full = _output(d, h, None)
    full_norm_sq = sum(a * a for r in full for a in r)
    if full_norm_sq == 0.0:
        raise MlpWidthPruneError(
            "calibration output is identically zero; cannot certify a relative error"
        )

    tokens = len(rows)
    scores: list[float] = []
    for j in range(intermediate):
        rms_h = math.sqrt(sum(h[t][j] ** 2 for t in range(tokens)) / tokens)
        col_norm = math.sqrt(sum(d[i][j] ** 2 for i in range(hidden)))
        scores.append(rms_h * col_norm)
    ranking = tuple(sorted(range(intermediate), key=lambda j: (-scores[j], j)))

    # Walk prefixes of the ranking, maintaining the exact residual
    # Y_full - Y_prefix incrementally.  Error is recomputed from the
    # residual at every step (not estimated from scores); note it need not
    # be monotone in k when neuron contributions cancel, so the first
    # prefix meeting the target is taken and certified as-is.
    residual = [r[:] for r in full]
    chosen_k: int | None = None
    chosen_err = math.inf
    err0 = 1.0  # residual == full
    if err0 <= target:
        chosen_k, chosen_err = 0, err0
    else:
        for k, j in enumerate(ranking, start=1):
            for t in range(tokens):
                hj = h[t][j]
                if hj == 0.0:
                    continue
                rt = residual[t]
                for i in range(hidden):
                    rt[i] -= d[i][j] * hj
            err = math.sqrt(
                sum(a * a for r in residual for a in r) / full_norm_sq
            )
            if err <= target or (target == 0.0 and err <= 1e-12):
                chosen_k, chosen_err = k, err
                break
    if chosen_k is None:
        # Keeping everything gives error 0 <= target, so this is unreachable
        # unless floating-point residue exceeds a zero target; refuse then.
        raise MlpWidthPruneError(
            "no prefix of the ranking meets the target exactly (refusing)"
        )
    if max_keep is not None and chosen_k > max_keep:
        raise MlpWidthPruneError(
            f"target {target} needs keep={chosen_k} > max_keep={max_keep} (refusing)"
        )

    keep_set = set(ranking[:chosen_k])
    approx = _output(d, h, keep_set)
    exact_err = _rel_frobenius_error(full, approx)
    if exact_err > target and not (target == 0.0 and exact_err <= 1e-12):
        raise MlpWidthPruneError("certificate recomputation disagrees (refusing)")
    max_token_rel = 0.0
    for rf, ra in zip(full, approx):
        den = math.sqrt(sum(a * a for a in rf))
        num = math.sqrt(sum((a - b) ** 2 for a, b in zip(rf, ra)))
        rel = num / den if den > 0.0 else (0.0 if num == 0.0 else math.inf)
        max_token_rel = max(max_token_rel, rel)

    return MlpWidthPlan(
        hidden=hidden,
        intermediate=intermediate,
        keep=tuple(sorted(keep_set)),
        ranking=ranking,
        scores=tuple(scores),
        target_max_rel_error=target,
        calibration_rel_frobenius_error=exact_err,
        calibration_max_token_rel_error=max_token_rel,
        calibration_tokens=tokens,
    )


def sliced_matrices(
    plan: MlpWidthPlan,
    gate: object,
    up: object,
    down: object,
    *,
    enabled: bool = False,
) -> tuple[tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...], tuple[tuple[float, ...], ...]]:
    """Return the physically sliced (gate, up, down) for the plan's kept set."""
    _require_enabled(enabled)
    if not isinstance(plan, MlpWidthPlan):
        raise MlpWidthPruneError("plan must be an MlpWidthPlan")
    g, u, d, hidden, intermediate = _validate_block(gate, up, down)
    if hidden != plan.hidden or intermediate != plan.intermediate:
        raise MlpWidthPruneError("block shape does not match the plan")
    gate_s = tuple(tuple(g[j]) for j in plan.keep)
    up_s = tuple(tuple(u[j]) for j in plan.keep)
    down_s = tuple(tuple(d[i][j] for j in plan.keep) for i in range(hidden))
    return gate_s, up_s, down_s


def mlp_output(
    gate: object,
    up: object,
    down: object,
    activations: object,
    *,
    keep: tuple[int, ...] | None = None,
    enabled: bool = False,
) -> tuple[tuple[float, ...], ...]:
    """Exact SwiGLU MLP output, optionally restricted to a kept-neuron set."""
    _require_enabled(enabled)
    g, u, d, hidden, intermediate = _validate_block(gate, up, down)
    rows = _validate_activations(activations, hidden)
    _check_work(len(rows), hidden, intermediate)
    keep_set: set[int] | None = None
    if keep is not None:
        if isinstance(keep, (str, bytes)) or not hasattr(keep, "__iter__"):
            raise MlpWidthPruneError("keep must be a sequence of neuron indices")
        keep_set = set()
        for j in keep:  # type: ignore[union-attr]
            if isinstance(j, bool) or not isinstance(j, int) or not (0 <= j < intermediate):
                raise MlpWidthPruneError("keep indices must be ints in [0, intermediate)")
            if j in keep_set:
                raise MlpWidthPruneError("keep indices must not repeat")
            keep_set.add(j)
    h = _hidden_activations(g, u, rows)
    return tuple(tuple(r) for r in _output(d, h, keep_set))


def assert_eval_error(
    plan: MlpWidthPlan,
    gate: object,
    up: object,
    down: object,
    activations: object,
    *,
    max_rel_error: float,
    enabled: bool = False,
) -> float:
    """Shift guard: exact full-vs-pruned relative error on new activations.

    Returns the measured error; refuses if it exceeds ``max_rel_error``.
    This is the live check that must pass before a pruned block is trusted
    on data unlike the calibration set.
    """
    _require_enabled(enabled)
    if not isinstance(plan, MlpWidthPlan):
        raise MlpWidthPruneError("plan must be an MlpWidthPlan")
    ceiling = _validate_target(max_rel_error, "max_rel_error")
    g, u, d, hidden, intermediate = _validate_block(gate, up, down)
    if hidden != plan.hidden or intermediate != plan.intermediate:
        raise MlpWidthPruneError("block shape does not match the plan")
    rows = _validate_activations(activations, hidden)
    _check_work(len(rows), hidden, intermediate)
    h = _hidden_activations(g, u, rows)
    full = _output(d, h, None)
    if sum(a * a for r in full for a in r) == 0.0:
        raise MlpWidthPruneError(
            "eval output is identically zero; cannot certify a relative error"
        )
    approx = _output(d, h, set(plan.keep))
    err = _rel_frobenius_error(full, approx)
    if err > ceiling:
        raise MlpWidthPruneError(
            f"eval relative error {err:.6g} exceeds ceiling {ceiling:.6g} (refusing)"
        )
    return err


def storage_bytes(
    hidden: int,
    intermediate: int,
    keep_count: int,
    *,
    bytes_per_param: int = 2,
    layers: int = 1,
    index_bytes: int = 4,
    enabled: bool = False,
) -> StorageAccounting:
    """Byte accounting from caller-declared geometry (arithmetic, not a claim).

    Dense: ``layers * 3 * hidden * intermediate`` params.  Pruned:
    ``layers * 3 * hidden * keep_count`` params plus one kept-index list of
    ``keep_count`` indices per layer, charged to the pruned side.
    """
    _require_enabled(enabled)
    for name, value, lo, hi in (
        ("hidden", hidden, 1, 1_000_000),
        ("intermediate", intermediate, 1, 1_000_000),
        ("keep_count", keep_count, 0, 1_000_000),
        ("bytes_per_param", bytes_per_param, 1, 8),
        ("layers", layers, 1, 100_000),
        ("index_bytes", index_bytes, 1, 8),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
            raise MlpWidthPruneError(f"{name} must be an int in [{lo}, {hi}]")
    if keep_count > intermediate:
        raise MlpWidthPruneError("keep_count must be <= intermediate")
    dense = layers * 3 * hidden * intermediate * bytes_per_param
    index_total = layers * keep_count * index_bytes
    pruned = layers * 3 * hidden * keep_count * bytes_per_param + index_total
    return StorageAccounting(
        dense_bytes=dense,
        pruned_bytes=pruned,
        index_bytes_total=index_total,
        ratio=pruned / dense,
    )
