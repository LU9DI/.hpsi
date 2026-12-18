"""Opt-in MLP neuron-sparsity predictor (reference implementation, stdlib only).

Gap this fills: the certified sparse down-projection slice can skip
down-proj columns only *after* the intermediate activations ``h`` are
known, which means the gate/up projections (two of the three MLP
matrices, the bulk of per-layer weight bytes) were already fetched and
computed densely.  This module predicts, from the layer input ``x``
alone, which intermediate neurons will carry most of the activation
magnitude, so a caller can fetch/compute only those gate/up rows and
zero the rest (the DejaVu / PowerInfer direction, re-derived here as a
small standalone reference; no external code).

Design (deliberately small and auditable):

* Features: ``phi(x) = [1, R x, relu(R x)]`` where ``R`` is a fixed
  seeded Gaussian projection ``hidden -> rank``.  ``R`` is regenerated
  from the seed, so it costs **zero stored bytes**; only the learned
  head ``W`` (``(2*rank+1) x neurons``) is stored.
* Fit: ridge regression from calibration pairs ``(x, activations)``
  supplied by the caller, target ``|activation|`` per neuron, closed
  form via one shared Gram matrix and Gaussian elimination with
  partial pivoting.  No calibration data is bundled or downloaded.
* Plan: deterministic top-k by predicted score (ties by neuron index).
  Fail-closed guardrail: if the requested fetch ratio exceeds the
  caller's ``max_fetch_ratio`` cap, the plan degrades to **dense**
  (fetch every neuron) instead of silently fetching almost everything
  through the sparse path; the caller sees ``dense_fallback=True``.
* Apply: computes ``silu(gate_i . x) * (up_i . x)`` exactly for fetched
  neurons from caller-supplied rows (exact coverage required, any
  order), zero elsewhere.  ``dense_materialized`` is always 0: the
  full gate/up matrices are never required by this module.

This is **lossy and opt-in**: neurons not fetched contribute exactly
zero instead of their true activation.  There is no error certificate
(the missed activations are precisely what was not computed); quality
impact on a real model is unmeasured and must be calibrated/validated
by the caller on real activations before any use.  Nothing here is
wired into a forward pass by default; importing this module changes
no behaviour anywhere.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


class NeuronPredictorError(ValueError):
    """Raised on any invalid input; no partial result is produced."""


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _check_vector(vec, length, what):
    if not isinstance(vec, (list, tuple)) or len(vec) != length:
        raise NeuronPredictorError(f"{what} must be a sequence of length {length}")
    for v in vec:
        if not _is_number(v):
            raise NeuronPredictorError(f"{what} contains a non-finite/non-numeric value")


@dataclass(frozen=True)
class FetchPlan:
    neurons: tuple          # sorted tuple of neuron indices to fetch
    dense_fallback: bool    # True when the ratio cap forced a dense plan
    requested_k: int


class NeuronSparsityPredictor:
    """Predict top-k MLP intermediate neurons from the layer input."""

    def __init__(self, hidden, neurons, rank=24, *, enabled=False, seed=1234):
        if enabled is not True:
            raise NeuronPredictorError("opt-in required: pass enabled=True exactly")
        for name, v in (("hidden", hidden), ("neurons", neurons), ("rank", rank)):
            if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
                raise NeuronPredictorError(f"{name} must be a positive int")
        if rank > 64:
            raise NeuronPredictorError("rank capped at 64 (reference solver bound)")
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise NeuronPredictorError("seed must be an int")
        self.hidden = hidden
        self.neurons = neurons
        self.rank = rank
        self.seed = seed
        rng = random.Random(seed)
        scale = 1.0 / math.sqrt(hidden)
        self._proj = [[rng.gauss(0.0, scale) for _ in range(hidden)]
                      for _ in range(rank)]
        self._head = None        # (2*rank+1) x neurons, set by fit()
        self._calibration = 0
        self.stats = {"fits": 0, "plans": 0, "dense_fallbacks": 0, "applies": 0}

    # -- features -----------------------------------------------------
    def _features(self, x):
        v = [math.fsum(row[h] * x[h] for h in range(self.hidden))
             for row in self._proj]
        return [1.0] + v + [t if t > 0.0 else 0.0 for t in v]

    @property
    def feature_dim(self):
        return 2 * self.rank + 1

    @property
    def fitted(self):
        return self._head is not None

    # -- fit ----------------------------------------------------------
    def fit(self, xs, activations, *, ridge=1.0):
        """Ridge-fit predicted |activation| from calibration pairs.

        Fail-closed: any malformed pair aborts the whole fit and leaves
        any previous head untouched.
        """
        if not _is_number(ridge) or ridge <= 0:
            raise NeuronPredictorError("ridge must be a positive finite number")
        if not isinstance(xs, (list, tuple)) or not isinstance(activations, (list, tuple)):
            raise NeuronPredictorError("xs/activations must be sequences")
        if len(xs) != len(activations) or len(xs) == 0:
            raise NeuronPredictorError("need >=1 calibration pair, xs/activations aligned")
        for x in xs:
            _check_vector(x, self.hidden, "calibration x")
        for a in activations:
            _check_vector(a, self.neurons, "calibration activations")

        phis = [self._features(x) for x in xs]
        d = self.feature_dim
        t_count = len(phis)
        # Gram matrix G = Phi^T Phi + ridge*I ; B = Phi^T |A|
        gram = [[0.0] * d for _ in range(d)]
        rhs = [[0.0] * self.neurons for _ in range(d)]
        for t in range(t_count):
            phi = phis[t]
            a = activations[t]
            for i in range(d):
                pi = phi[i]
                if pi == 0.0:
                    continue
                grow = gram[i]
                for j in range(i, d):
                    grow[j] += pi * phi[j]
                brow = rhs[i]
                for n in range(self.neurons):
                    brow[n] += pi * abs(a[n])
        for i in range(d):
            for j in range(i):
                gram[i][j] = gram[j][i]
            gram[i][i] += ridge

        # Gaussian elimination with partial pivoting, multiple RHS.
        for c in range(d):
            piv = max(range(c, d), key=lambda r: abs(gram[r][c]))
            if abs(gram[piv][c]) < 1e-12:
                raise NeuronPredictorError("singular calibration system")
            if piv != c:
                gram[c], gram[piv] = gram[piv], gram[c]
                rhs[c], rhs[piv] = rhs[piv], rhs[c]
            pivot_val = gram[c][c]
            for r in range(d):
                if r == c:
                    continue
                factor = gram[r][c] / pivot_val
                if factor == 0.0:
                    continue
                for j in range(c, d):
                    gram[r][j] -= factor * gram[c][j]
                rrow, crow = rhs[r], rhs[c]
                for n in range(self.neurons):
                    rrow[n] -= factor * crow[n]
        head = [[rhs[i][n] / gram[i][i] for n in range(self.neurons)]
                for i in range(d)]
        for row in head:
            for v in row:
                if not math.isfinite(v):
                    raise NeuronPredictorError("non-finite fitted head")
        self._head = head
        self._calibration = t_count
        self.stats["fits"] += 1
        return self

    # -- predict / plan ----------------------------------------------
    def predict_scores(self, x):
        if self._head is None:
            raise NeuronPredictorError("predictor is not fitted")
        _check_vector(x, self.hidden, "x")
        phi = self._features(x)
        scores = [0.0] * self.neurons
        for i, pi in enumerate(phi):
            if pi == 0.0:
                continue
            row = self._head[i]
            for n in range(self.neurons):
                scores[n] += pi * row[n]
        for s in scores:
            if not math.isfinite(s):
                raise NeuronPredictorError("non-finite predicted score")
        return scores

    def plan(self, x, k, *, max_fetch_ratio=0.5):
        """Deterministic top-k fetch plan; dense fallback above the cap."""
        if not isinstance(k, int) or isinstance(k, bool) or not (0 < k <= self.neurons):
            raise NeuronPredictorError("k must be an int in [1, neurons]")
        if not _is_number(max_fetch_ratio) or not (0.0 < max_fetch_ratio <= 1.0):
            raise NeuronPredictorError("max_fetch_ratio must be in (0, 1]")
        scores = self.predict_scores(x)  # also enforces fitted + valid x
        self.stats["plans"] += 1
        if k / self.neurons > max_fetch_ratio:
            self.stats["dense_fallbacks"] += 1
            return FetchPlan(tuple(range(self.neurons)), True, k)
        order = sorted(range(self.neurons), key=lambda n: (-scores[n], n))
        return FetchPlan(tuple(sorted(order[:k])), False, k)

    # -- apply --------------------------------------------------------
    def apply_sparse(self, x, plan, gate_rows, up_rows):
        """Exact SwiGLU activations for fetched neurons, zero elsewhere.

        ``gate_rows``/``up_rows``: dict {neuron_index: row} covering
        exactly ``plan.neurons``.  Missing/extra/ragged rows abort.
        """
        _check_vector(x, self.hidden, "x")
        if not isinstance(plan, FetchPlan):
            raise NeuronPredictorError("plan must be a FetchPlan from plan()")
        for name, rows in (("gate_rows", gate_rows), ("up_rows", up_rows)):
            if not isinstance(rows, dict) or set(rows.keys()) != set(plan.neurons):
                raise NeuronPredictorError(
                    f"{name} must cover exactly the planned neurons")
            for idx in plan.neurons:
                _check_vector(rows[idx], self.hidden, f"{name}[{idx}]")
        out = [0.0] * self.neurons
        for idx in plan.neurons:
            g = math.fsum(gate_rows[idx][h] * x[h] for h in range(self.hidden))
            u = math.fsum(up_rows[idx][h] * x[h] for h in range(self.hidden))
            # numerically stable silu
            if g >= 0:
                silu = g / (1.0 + math.exp(-g))
            else:
                e = math.exp(g)
                silu = g * e / (1.0 + e)
            out[idx] = silu * u
        self.stats["applies"] += 1
        return out

    # -- accounting ---------------------------------------------------
    def memory_plan(self, k, *, bytes_per_weight=2):
        """Byte arithmetic only (allocates nothing).

        Stored predictor bytes = head only (projection regenerates from
        the seed).  Fetched gate+up bytes assume ``bytes_per_weight``
        per weight for the ``k`` fetched rows of both matrices.
        """
        if not isinstance(k, int) or isinstance(k, bool) or not (0 < k <= self.neurons):
            raise NeuronPredictorError("k must be an int in [1, neurons]")
        if not isinstance(bytes_per_weight, int) or isinstance(bytes_per_weight, bool) \
                or bytes_per_weight <= 0:
            raise NeuronPredictorError("bytes_per_weight must be a positive int")
        head_bytes = self.feature_dim * self.neurons * bytes_per_weight
        dense_gate_up = 2 * self.neurons * self.hidden * bytes_per_weight
        fetched_gate_up = 2 * k * self.hidden * bytes_per_weight
        return {
            "predictor_head_bytes": head_bytes,
            "projection_stored_bytes": 0,
            "dense_gate_up_bytes": dense_gate_up,
            "fetched_gate_up_bytes": fetched_gate_up,
            "fetch_ratio": k / self.neurons,
            "dense_materialized": 0,
        }
