"""Opt-in/shadow CacheBlend-style KV chunk reuse planner (stdlib only).

Prefix/radix reuse (queued night20) only hits when a cached prompt is an
exact prefix of the new one. CacheBlend-style reuse instead splices cached
KV *chunks* from arbitrary positions (e.g. retrieved RAG passages in a new
order) and selectively recomputes the few tokens whose KV deviates most
from what full prefill would produce (HKVD: high KV deviation), restoring
cross-attention between chunks at a fraction of full-prefill cost.

This module is only the *planner*: given per-token deviation scores
(supplied by a caller/shadow probe, never computed here), it picks the
global top-k tokens to recompute under a recompute budget and reports
honest residual-deviation proxies. It does not store, load, splice or
recompute any real KV, runs no model, downloads nothing, and makes no
quality/latency claim. Default behaviour elsewhere is unchanged: nothing
imports this module, and every entry point requires ``enabled=True``
exactly (``1`` is rejected).
"""

from __future__ import annotations

import math
from typing import Any

MAX_CHUNKS = 64
MAX_TOKENS_PER_CHUNK = 4096
MAX_TOTAL_TOKENS = 16384
_ENTRY_KEYS = {
    "kind", "shadow", "quality_claim", "downloaded_bytes", "total_tokens",
    "recompute_tokens", "reused_tokens", "reuse_ratio",
}


class CacheBlendError(ValueError):
    """Fail-closed validation error; no partial plan is ever returned."""


def _check_enabled(enabled: Any) -> None:
    if enabled is not True:
        raise CacheBlendError("opt-in required: enabled=True exactly")


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def plan_reuse(chunks: Any, recompute_fraction: Any, *,
               kv_bytes_per_token: Any = None,
               enabled: Any = False) -> dict:
    """Plan selective recompute for spliced cached KV chunks.

    ``chunks``: list of ``{"chunk_id": str, "deviations": [float, ...]}``
    where ``deviations[i]`` >= 0 is the caller-measured KV deviation of
    token ``i`` if reused as-is. ``recompute_fraction`` in [0, 1] sets
    ``k = ceil(fraction * total_tokens)`` tokens recomputed, chosen
    globally by highest deviation (deterministic tie-break: chunk order,
    then token index). Returns per-chunk recompute indices (sorted),
    reuse counts and residual-deviation proxies for the reused tokens.
    """
    _check_enabled(enabled)
    if not _is_number(recompute_fraction) or not math.isfinite(recompute_fraction):
        raise CacheBlendError("recompute_fraction must be a finite number")
    if not 0.0 <= float(recompute_fraction) <= 1.0:
        raise CacheBlendError("recompute_fraction must be in [0, 1]")
    if kv_bytes_per_token is not None:
        if (not isinstance(kv_bytes_per_token, int)
                or isinstance(kv_bytes_per_token, bool)
                or kv_bytes_per_token <= 0):
            raise CacheBlendError("kv_bytes_per_token must be a positive int")
    if not isinstance(chunks, list) or not chunks:
        raise CacheBlendError("chunks must be a non-empty list")
    if len(chunks) > MAX_CHUNKS:
        raise CacheBlendError(f"too many chunks (cap {MAX_CHUNKS})")

    seen_ids: set[str] = set()
    parsed: list[tuple[str, list[float]]] = []
    total = 0
    for chunk in chunks:
        if not isinstance(chunk, dict) or set(chunk) != {"chunk_id", "deviations"}:
            raise CacheBlendError("each chunk needs exactly chunk_id+deviations")
        cid, devs = chunk["chunk_id"], chunk["deviations"]
        if not isinstance(cid, str) or not cid:
            raise CacheBlendError("chunk_id must be a non-empty str")
        if cid in seen_ids:
            raise CacheBlendError(f"duplicate chunk_id {cid!r}")
        seen_ids.add(cid)
        if not isinstance(devs, list) or not devs:
            raise CacheBlendError("deviations must be a non-empty list")
        if len(devs) > MAX_TOKENS_PER_CHUNK:
            raise CacheBlendError(f"chunk too large (cap {MAX_TOKENS_PER_CHUNK})")
        vals: list[float] = []
        for d in devs:
            if not _is_number(d) or not math.isfinite(d) or d < 0:
                raise CacheBlendError("deviations must be finite numbers >= 0")
            vals.append(float(d))
        total += len(vals)
        if total > MAX_TOTAL_TOKENS:
            raise CacheBlendError(f"too many tokens (cap {MAX_TOTAL_TOKENS})")
        parsed.append((cid, vals))

    k = math.ceil(float(recompute_fraction) * total)
    # Global HKVD selection; sort key makes ties deterministic.
    ranked = sorted(
        ((dev, ci, ti) for ci, (_, vals) in enumerate(parsed)
         for ti, dev in enumerate(vals)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    chosen: set[tuple[int, int]] = {(ci, ti) for _, ci, ti in ranked[:k]}

    per_chunk = []
    reused_devs: list[float] = []
    recomputed_devs: list[float] = []
    for ci, (cid, vals) in enumerate(parsed):
        idx = sorted(ti for (c, ti) in chosen if c == ci)
        idx_set = set(idx)
        for ti, dev in enumerate(vals):
            (recomputed_devs if ti in idx_set else reused_devs).append(dev)
        per_chunk.append({
            "chunk_id": cid,
            "token_count": len(vals),
            "recompute_indices": idx,
            "reused_tokens": len(vals) - len(idx),
        })

    reused = total - k
    plan = {
        "kind": "cacheblend_reuse_plan",
        "shadow": True,
        "quality_claim": False,
        "downloaded_bytes": 0,
        "total_tokens": total,
        "recompute_tokens": k,
        "reused_tokens": reused,
        "reuse_ratio": reused / total,
        "recompute_fraction_requested": float(recompute_fraction),
        "prefill_tokens_avoided": reused,
        # Residual risk proxies over tokens reused as-is (not quality):
        "mean_reused_deviation": (sum(reused_devs) / len(reused_devs)
                                  if reused_devs else 0.0),
        "max_reused_deviation": max(reused_devs) if reused_devs else 0.0,
        "mean_recomputed_deviation": (sum(recomputed_devs) / len(recomputed_devs)
                                      if recomputed_devs else 0.0),
        "no_recompute_risk": k == 0 and bool(reused_devs) and max(reused_devs) > 0,
        "chunks": per_chunk,
    }
    if kv_bytes_per_token is not None:
        # KV bytes that must be read/spliced for reused tokens; this is
        # traffic, not a saving claim -- recomputed tokens still write KV.
        plan["reused_kv_bytes"] = reused * kv_bytes_per_token
    return plan


def validate_plan_entry(entry: Any, *, enabled: Any = False) -> dict:
    """Fail-closed check of a persisted plan summary entry."""
    _check_enabled(enabled)
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        raise CacheBlendError("entry keys must match exactly")
    if entry["kind"] != "cacheblend_reuse_plan":
        raise CacheBlendError("wrong kind")
    if entry["shadow"] is not True or entry["quality_claim"] is not False:
        raise CacheBlendError("shadow/quality_claim flags corrupted")
    if entry["downloaded_bytes"] != 0 or isinstance(entry["downloaded_bytes"], bool):
        raise CacheBlendError("downloaded_bytes must be 0")
    for key in ("total_tokens", "recompute_tokens", "reused_tokens"):
        v = entry[key]
        if not isinstance(v, int) or isinstance(v, bool) or v < 0:
            raise CacheBlendError(f"{key} must be a non-negative int")
    if entry["total_tokens"] == 0:
        raise CacheBlendError("total_tokens must be > 0")
    if entry["recompute_tokens"] + entry["reused_tokens"] != entry["total_tokens"]:
        raise CacheBlendError("token counts inconsistent")
    ratio = entry["reuse_ratio"]
    if not _is_number(ratio) or not math.isfinite(ratio):
        raise CacheBlendError("reuse_ratio must be finite")
    if abs(float(ratio) - entry["reused_tokens"] / entry["total_tokens"]) > 1e-9:
        raise CacheBlendError("reuse_ratio inconsistent with counts")
    return dict(entry)
