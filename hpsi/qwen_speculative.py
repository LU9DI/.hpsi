"""Opt-in exact speculative-decoding verification (night13 slice).

Why: a heavy target model streamed block-by-block (the HPSI path)
pays one full forward per emitted token.  Speculative decoding lets
a cheap draft propose ``k`` tokens and the target verify all of them
in ONE parallel forward (``k + 1`` positions).  Done with rejection
sampling, the emitted tokens follow the target distribution exactly
(Leviathan et al. 2023; Chen et al. 2023) -- quality is unchanged by
construction, unlike draft-only or truncated approximations.

This module is only the verifier/accounting core.  It owns no
weights, downloads nothing, and imports nothing from the rest of the
package; the caller supplies probability rows (e.g. from the queued
streamed lm_head + sampler slices) for the draft (``q``, shape
``(k, vocab)``) and the target (``p``, shape ``(k + 1, vocab)`` --
the extra row is the bonus position after the last draft token).
Exactness requires FULL rows: a top-k/truncated row does not sum to
1 and is rejected fail-closed rather than silently approximated.

Semantics:
- ``verify_sampled``: draft token ``x`` at position ``i`` is accepted
  with probability ``min(1, p_i(x) / q_i(x))``.  On the first
  rejection, one token is sampled from the normalized residual
  ``norm(max(0, p_i - q_i))`` and the round ends.  If all ``k`` are
  accepted, one bonus token is sampled from ``p_k``.  Either way a
  round emits ``accepted + 1`` tokens for 1 target forward.
- ``verify_greedy``: the temperature-0 special case -- accept the
  longest draft prefix equal to the target argmax, then emit the
  target argmax at the first divergence (or the bonus argmax).

Fail-closed contract: shapes, finiteness, non-negativity and row
sums (== 1 within 1e-6) are validated; a draft token with
``q_i(x) == 0`` is inconsistent with the claimed draft distribution
and raises; bools are not ints; the RNG must be an explicit
``numpy.random.Generator`` supplied by the caller (no hidden global
randomness).  Nothing here is wired into generation yet and defaults
elsewhere are unchanged.

Non-claims: no latency claim.  One target forward over ``k + 1``
positions is not free, draft forwards cost something, and acceptance
depends on the real draft/target pair -- none of that is measured
here.  ``expected_tokens_per_round`` is the standard i.i.d.-alpha
arithmetic only, for planning ``k`` before any real run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "SpeculativeResult",
    "acceptance_probability",
    "expected_tokens_per_round",
    "verify_greedy",
    "verify_sampled",
]

_MAX_K = 1024
_SUM_TOL = 1e-6


@dataclass(frozen=True)
class SpeculativeResult:
    """Outcome of one verification round."""

    tokens: tuple[int, ...]  # emitted tokens, len == accepted + 1
    accepted: int  # draft tokens accepted (0..k)
    rejected: bool  # True if a draft token was rejected (vs bonus)
    target_forwards: int = 1  # one parallel verify forward per round
    draft_forwards: int = 0  # == k, set by the verifier


def _check_int(name: str, value: int, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _draft_tokens(draft_tokens) -> tuple[int, ...]:
    if isinstance(draft_tokens, (str, bytes)):
        raise TypeError("draft_tokens must be a sequence of ints")
    tokens = tuple(_check_int("draft token", t, 0) for t in draft_tokens)
    if not tokens:
        raise ValueError("draft_tokens must propose at least 1 token")
    if len(tokens) > _MAX_K:
        raise ValueError(f"draft length k must be <= {_MAX_K}, got {len(tokens)}")
    return tokens


def _prob_rows(name: str, probs, rows: int) -> np.ndarray:
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (rows, vocab), got shape {arr.shape}")
    if arr.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows, got {arr.shape[0]}")
    if arr.shape[1] < 2:
        raise ValueError(f"{name} vocab must be >= 2, got {arr.shape[1]}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    sums = arr.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > _SUM_TOL):
        raise ValueError(
            f"{name} rows must sum to 1 within {_SUM_TOL} (full rows only; "
            f"truncated/top-k rows break exactness), got sums {sums.tolist()}"
        )
    return arr


def _sample(rng: np.random.Generator, probs: np.ndarray) -> int:
    # Inverse-CDF on the caller-supplied row; row already validated.
    u = float(rng.random())
    idx = int(np.searchsorted(np.cumsum(probs), u, side="right"))
    return min(idx, probs.shape[0] - 1)  # u < 1; guard fp cumsum tail


def verify_sampled(draft_tokens, draft_probs, target_probs, rng) -> SpeculativeResult:
    """Verify ``k`` sampled draft tokens against target rows ``p``.

    ``draft_probs`` is ``q`` with shape ``(k, vocab)``;
    ``target_probs`` is ``p`` with shape ``(k + 1, vocab)``.
    Emitted tokens follow the target distribution exactly.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator supplied by the caller")
    tokens = _draft_tokens(draft_tokens)
    k = len(tokens)
    q = _prob_rows("draft_probs", draft_probs, k)
    p = _prob_rows("target_probs", target_probs, k + 1)
    if q.shape[1] != p.shape[1]:
        raise ValueError(f"vocab mismatch: draft {q.shape[1]} vs target {p.shape[1]}")
    vocab = q.shape[1]
    for i, x in enumerate(tokens):
        if x >= vocab:
            raise ValueError(f"draft token {x} out of vocab {vocab}")
        if q[i, x] <= 0.0:
            raise ValueError(
                f"draft token {x} at position {i} has q=0: inconsistent "
                "with the claimed draft distribution"
            )

    emitted: list[int] = []
    for i, x in enumerate(tokens):
        accept_p = min(1.0, float(p[i, x]) / float(q[i, x]))
        if float(rng.random()) < accept_p:
            emitted.append(x)
            continue
        residual = np.maximum(0.0, p[i] - q[i])
        mass = float(residual.sum())
        if mass <= 0.0:  # unreachable in exact arithmetic; fail closed
            raise ValueError("rejection with zero residual mass (p == q?)")
        emitted.append(_sample(rng, residual / mass))
        return SpeculativeResult(
            tokens=tuple(emitted), accepted=i, rejected=True, draft_forwards=k
        )
    emitted.append(_sample(rng, p[k]))  # bonus token
    return SpeculativeResult(
        tokens=tuple(emitted), accepted=k, rejected=False, draft_forwards=k
    )


def verify_greedy(draft_tokens, target_argmax, vocab_size: int) -> SpeculativeResult:
    """Temperature-0 verification against ``k + 1`` target argmax ids."""
    vocab = _check_int("vocab_size", vocab_size, 2)
    tokens = _draft_tokens(draft_tokens)
    k = len(tokens)
    if isinstance(target_argmax, (str, bytes)):
        raise TypeError("target_argmax must be a sequence of ints")
    argmax = tuple(_check_int("target argmax", t, 0) for t in target_argmax)
    if len(argmax) != k + 1:
        raise ValueError(f"target_argmax must have k+1={k + 1} ids, got {len(argmax)}")
    for t in tokens + argmax:
        if t >= vocab:
            raise ValueError(f"token {t} out of vocab {vocab}")
    for i, x in enumerate(tokens):
        if x != argmax[i]:
            return SpeculativeResult(
                tokens=tokens[:i] + (argmax[i],),
                accepted=i,
                rejected=True,
                draft_forwards=k,
            )
    return SpeculativeResult(
        tokens=tokens + (argmax[k],), accepted=k, rejected=False, draft_forwards=k
    )


def acceptance_probability(draft_row, target_row) -> float:
    """P(accept) for one position: ``sum_x min(p(x), q(x))`` in [0, 1]."""
    q = _prob_rows("draft_row", np.asarray(draft_row)[None, :], 1)[0]
    p = _prob_rows("target_row", np.asarray(target_row)[None, :], 1)[0]
    if q.shape != p.shape:
        raise ValueError(f"vocab mismatch: draft {q.shape[0]} vs target {p.shape[0]}")
    return float(np.minimum(p, q).sum())


def expected_tokens_per_round(alpha: float, k: int) -> float:
    """E[tokens] per target forward under i.i.d. acceptance ``alpha``.

    ``(1 - alpha**(k+1)) / (1 - alpha)``; ``alpha=1`` gives ``k + 1``,
    ``alpha=0`` gives 1 (the residual/bonus token only).  Planning
    arithmetic only -- real alpha is position- and pair-dependent.
    """
    k = _check_int("k", k, 1)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
        raise TypeError("alpha must be a real number")
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if alpha == 1.0:
        return float(k + 1)
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)
