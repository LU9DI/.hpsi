"""Opt-in Mixture-of-Depths capacity planner (shadow, stdlib only).

Mixture-of-Depths (MoD) routes only a subset of tokens through each
transformer layer; the rest bypass the layer through the residual
stream.  This module is ONLY a planner: given *declared* per-layer
router scores for one sequence, it allocates a total kept-token budget
across layers exactly (dynamic programming) so the retained router
score mass is maximal, and reports which token indices each layer
would process.

It does not run a model, move weights, or claim quality: router scores
are a declared proxy input.  A real MoD model must be trained with the
router; applying token dropping to a dense pretrained model without
training/evaluation is out of scope and gated.  Nothing imports this
module by default; ``enabled=True`` (exact bool) is required.
"""
from __future__ import annotations

import math

__all__ = ["MoDError", "plan_mod", "verify_entry"]

_MAX_LAYERS = 64
_MAX_TOKENS = 512
_MAX_DP_CELLS = 262_144
_LAYER_KEYS = {"layer_id", "router_scores", "min_keep", "max_keep"}


class MoDError(ValueError):
    """Raised fail-closed on any invalid input or tampered entry."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _validate(layers, budget, enabled):
    if enabled is not True:
        raise MoDError("opt-in required: enabled=True (exact bool)")
    if not isinstance(layers, list) or not layers:
        raise MoDError("layers must be a non-empty list")
    if len(layers) > _MAX_LAYERS:
        raise MoDError(f"too many layers (>{_MAX_LAYERS})")
    if not _is_int(budget):
        raise MoDError("budget must be an int (bool rejected)")
    seen, n_tokens, parsed = set(), None, []
    for layer in layers:
        if not isinstance(layer, dict) or set(layer) != _LAYER_KEYS:
            raise MoDError(f"layer keys must be exactly {sorted(_LAYER_KEYS)}")
        lid = layer["layer_id"]
        if not isinstance(lid, str) or not lid or lid in seen:
            raise MoDError("layer_id must be a unique non-empty string")
        seen.add(lid)
        scores = layer["router_scores"]
        if not isinstance(scores, list) or not scores or len(scores) > _MAX_TOKENS:
            raise MoDError(f"router_scores must be a list of 1..{_MAX_TOKENS}")
        for s in scores:
            if isinstance(s, bool) or not isinstance(s, (int, float)):
                raise MoDError("router scores must be numbers (bool rejected)")
            if not math.isfinite(s) or s < 0:
                raise MoDError("router scores must be finite and >= 0")
        if n_tokens is None:
            n_tokens = len(scores)
        elif len(scores) != n_tokens:
            raise MoDError("all layers must score the same sequence length")
        lo, hi = layer["min_keep"], layer["max_keep"]
        if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= n_tokens):
            raise MoDError("need int 0 <= min_keep <= max_keep <= n_tokens")
        parsed.append((lid, [float(s) for s in scores], lo, hi))
    lo_sum = sum(p[2] for p in parsed)
    hi_sum = sum(p[3] for p in parsed)
    if not (lo_sum <= budget <= hi_sum):
        raise MoDError(f"budget {budget} outside feasible [{lo_sum}, {hi_sum}]")
    if len(parsed) * (budget + 1) > _MAX_DP_CELLS:
        raise MoDError("DP state space too large; refusing (fail-closed)")
    return parsed, n_tokens


def _prefix(scores):
    """prefix[k] = sum of top-k scores; order = indices by (-score, idx)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    prefix = [0.0]
    for i in order:
        prefix.append(prefix[-1] + scores[i])
    return order, prefix


def _uniform_baseline(parsed, prefixes, total_kept):
    """Same total kept, spread as evenly as min/max allow (round-robin)."""
    keeps = [p[2] for p in parsed]
    remaining = total_kept - sum(keeps)
    idx = 0
    while remaining > 0:
        progressed = False
        for j in range(len(parsed)):
            if remaining == 0:
                break
            pos = (idx + j) % len(parsed)
            if keeps[pos] < parsed[pos][3]:
                keeps[pos] += 1
                remaining -= 1
                progressed = True
        if not progressed:  # unreachable given budget <= sum(max_keep)
            return None
        idx += 1
    return {
        "keeps": keeps,
        "retained_score": math.fsum(prefixes[j][keeps[j]] for j in range(len(parsed))),
    }


def plan_mod(layers, budget, *, enabled=False):
    """Exact DP allocation of kept tokens across layers.

    Maximizes retained router-score mass subject to per-layer
    min/max keep and total kept <= budget (ties: fewer kept tokens).
    Returns a shadow entry dict; raises MoDError on any invalid input,
    never a partial plan.
    """
    parsed, n_tokens = _validate(layers, budget, enabled)
    orders, prefixes = [], []
    for _lid, scores, _lo, _hi in parsed:
        order, prefix = _prefix(scores)
        orders.append(order)
        prefixes.append(prefix)

    # dp[b] = (value, keeps_tuple) best using processed layers, kept == b.
    neg = float("-inf")
    dp = [neg] * (budget + 1)
    dp[0] = 0.0
    choices = []  # per layer: list over b of chosen k (or -1)
    for j, (_lid, _scores, lo, hi) in enumerate(parsed):
        ndp = [neg] * (budget + 1)
        choice = [-1] * (budget + 1)
        for b in range(budget + 1):
            if dp[b] == neg:
                continue
            for k in range(lo, hi + 1):
                nb = b + k
                if nb > budget:
                    break
                val = dp[b] + prefixes[j][k]
                if val > ndp[nb] + 1e-12:
                    ndp[nb] = val
                    choice[nb] = k
        dp = ndp
        choices.append(choice)
    # Best total kept <= budget; tie -> fewer kept.
    best_b, best_val = -1, neg
    for b in range(budget + 1):
        if dp[b] > best_val + 1e-12:
            best_b, best_val = b, dp[b]
    if best_b < 0:
        raise MoDError("no feasible allocation")
    keeps = [0] * len(parsed)
    b = best_b
    for j in range(len(parsed) - 1, -1, -1):
        k = choices[j][b]
        if k < 0:
            raise MoDError("internal reconstruction failure")
        keeps[j] = k
        b -= k

    total_score = math.fsum(prefixes[j][-1] for j in range(len(parsed)))
    retained = math.fsum(prefixes[j][keeps[j]] for j in range(len(parsed)))
    full = len(parsed) * n_tokens
    return {
        "kind": "hpsi_mixture_of_depths_plan",
        "shadow": True,
        "downloaded_bytes": 0,
        "budget": budget,
        "n_layers": len(parsed),
        "n_tokens": n_tokens,
        "total_kept": best_b,
        "full_token_layers": full,
        "compute_fraction": best_b / full,
        "retained_score": retained,
        "total_score": total_score,
        "retained_fraction": (retained / total_score) if total_score > 0 else 1.0,
        "layers": [
            {
                "layer_id": parsed[j][0],
                "keep": keeps[j],
                "selected_indices": sorted(orders[j][: keeps[j]]),
                "bypass_count": n_tokens - keeps[j],
                "retained_score": prefixes[j][keeps[j]],
            }
            for j in range(len(parsed))
        ],
        "uniform_baseline": _uniform_baseline(parsed, prefixes, best_b),
    }


def verify_entry(entry, layers, budget, *, enabled=False):
    """Recompute the plan and require exact equality (tamper-evident)."""
    if not isinstance(entry, dict):
        raise MoDError("entry must be a dict")
    expected = plan_mod(layers, budget, enabled=enabled)
    if entry != expected:
        raise MoDError("entry does not match recomputed plan (tampered/stale)")
    return True
