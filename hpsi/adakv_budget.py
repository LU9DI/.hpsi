"""Opt-in/shadow AdaKV-style adaptive per-head KV budget planner (stdlib).

Uniform KV eviction gives every attention head the same number of cached
tokens, but heads differ: retrieval/induction heads spread attention mass
over long ranges while local heads concentrate it on a few tokens. AdaKV-
style allocation instead splits one global KV token budget across heads
by need, so concentrated heads release budget to diffuse heads.

This module is only the *planner*. The caller (shadow probe) supplies,
per head, the marginal attention mass of its tokens sorted by importance
descending (``marginal_gains[j]`` = mass retained by keeping the j-th
most important token). The planner allocates integer tokens greedily by
highest next marginal gain (water-filling). Because validated gains are
non-increasing per head (separable concave objective), that greedy is
exactly optimal for the stated proxy, and the plan carries the
certificate: last allocated marginal >= first unallocated marginal.
It stores/loads/evicts no real KV, runs no model, downloads nothing and
makes no quality/PPL/latency claim: retained attention mass is a proxy
supplied by the caller, not a measured output error. Nothing imports
this module by default; every entry point requires ``enabled=True``
exactly (``1`` is rejected), and validation is fail-closed.
"""

from __future__ import annotations

import heapq
import math
from typing import Any

MAX_HEADS = 512
MAX_TOKENS_PER_HEAD = 4096
_EPS = 1e-12
_ENTRY_KEYS = {
    "kind", "shadow", "quality_claim", "downloaded_bytes", "num_heads",
    "total_budget", "allocated_tokens", "unused_budget", "min_per_head",
    "retained_mass_adaptive", "retained_mass_uniform", "gain_vs_uniform",
    "marginal_threshold", "next_marginal_max", "allocations",
    "uniform_tokens",
}


class AdaKVError(ValueError):
    """Fail-closed validation error; no partial plan is ever returned."""


def _check_enabled(enabled: Any) -> None:
    if enabled is not True:
        raise AdaKVError("opt-in required: enabled=True exactly")


def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _parse_heads(heads: Any, min_per_head: int) -> list[tuple[str, list[float]]]:
    if not isinstance(heads, list) or not heads:
        raise AdaKVError("heads must be a non-empty list")
    if len(heads) > MAX_HEADS:
        raise AdaKVError(f"too many heads (cap {MAX_HEADS})")
    seen: set[str] = set()
    parsed: list[tuple[str, list[float]]] = []
    for head in heads:
        if not isinstance(head, dict) or set(head) != {"head_id", "marginal_gains"}:
            raise AdaKVError("each head needs exactly head_id+marginal_gains")
        head_id, gains = head["head_id"], head["marginal_gains"]
        if not isinstance(head_id, str) or not head_id or len(head_id) > 128:
            raise AdaKVError("head_id must be a non-empty string (<=128 chars)")
        if head_id in seen:
            raise AdaKVError(f"duplicate head_id {head_id!r}")
        seen.add(head_id)
        if not isinstance(gains, list) or not gains:
            raise AdaKVError("marginal_gains must be a non-empty list")
        if len(gains) > MAX_TOKENS_PER_HEAD:
            raise AdaKVError(f"too many tokens per head (cap {MAX_TOKENS_PER_HEAD})")
        if min_per_head > len(gains):
            raise AdaKVError("min_per_head exceeds a head's token capacity")
        clean: list[float] = []
        total = 0.0
        for g in gains:
            if (not isinstance(g, (int, float)) or isinstance(g, bool)
                    or not math.isfinite(g) or not 0.0 <= float(g) <= 1.0):
                raise AdaKVError("marginal gains must be finite numbers in [0, 1]")
            if clean and float(g) > clean[-1] + _EPS:
                raise AdaKVError(
                    "marginal_gains must be non-increasing (sort tokens by "
                    "importance descending); concavity is required for the "
                    "optimality certificate")
            clean.append(float(g))
            total += float(g)
        if total > 1.0 + 1e-9:
            raise AdaKVError("marginal gains of a head sum to more than 1 (mass)")
        parsed.append((head_id, clean))
    return parsed


def _prefix(gains: list[float]) -> list[float]:
    out = [0.0]
    for g in gains:
        out.append(out[-1] + g)
    return out


def _uniform_tokens(caps: list[int], budget: int, floor: int) -> list[int]:
    """As-equal-as-possible allocation respecting floor and caps."""
    alloc = [floor] * len(caps)
    remaining = min(budget, sum(caps)) - sum(alloc)
    heap = [(alloc[i], i) for i in range(len(caps)) if alloc[i] < caps[i]]
    heapq.heapify(heap)
    while remaining > 0 and heap:
        cur, i = heapq.heappop(heap)
        alloc[i] = cur + 1
        remaining -= 1
        if alloc[i] < caps[i]:
            heapq.heappush(heap, (alloc[i], i))
    return alloc


def plan_budget(heads: Any, total_budget: Any, *, min_per_head: Any = 0,
                enabled: Any = False) -> dict:
    """Allocate ``total_budget`` KV tokens across heads by marginal gain.

    ``heads``: list of ``{"head_id": str, "marginal_gains": [float, ...]}``
    with gains non-increasing and summing to <= 1 per head.
    ``min_per_head`` is a hard floor for every head (e.g. sink+recent
    tokens that must survive regardless of measured mass); the budget
    must cover it. Ties break toward the head with fewer tokens, then
    head order (deterministic, no starvation on exact ties). Budget
    above total capacity is reported as
    ``unused_budget``, never invented into tokens. Returns the adaptive
    allocation, the uniform-baseline allocation for the same budget,
    mean retained-mass proxies for both, and the optimality certificate
    (``marginal_threshold`` >= ``next_marginal_max`` when both exist).
    """
    _check_enabled(enabled)
    if not _is_int(total_budget) or total_budget < 0:
        raise AdaKVError("total_budget must be a non-negative int")
    if not _is_int(min_per_head) or min_per_head < 0:
        raise AdaKVError("min_per_head must be a non-negative int")
    parsed = _parse_heads(heads, min_per_head)
    caps = [len(g) for _, g in parsed]
    if total_budget < min_per_head * len(parsed):
        raise AdaKVError("total_budget does not cover min_per_head floor")
    prefixes = [_prefix(g) for _, g in parsed]

    alloc = [min_per_head] * len(parsed)
    to_allocate = min(total_budget, sum(caps)) - sum(alloc)
    heap = [(-parsed[i][1][alloc[i]], alloc[i], i) for i in range(len(parsed))
            if alloc[i] < caps[i]]
    heapq.heapify(heap)
    threshold: float | None = None
    while to_allocate > 0 and heap:
        neg_gain, _, i = heapq.heappop(heap)
        alloc[i] += 1
        to_allocate -= 1
        threshold = -neg_gain
        if alloc[i] < caps[i]:
            heapq.heappush(heap, (-parsed[i][1][alloc[i]], alloc[i], i))
    next_max = -heap[0][0] if heap else None

    uniform = _uniform_tokens(caps, total_budget, min_per_head)
    n = len(parsed)
    retained_adaptive = sum(prefixes[i][alloc[i]] for i in range(n)) / n
    retained_uniform = sum(prefixes[i][uniform[i]] for i in range(n)) / n
    plan = {
        "kind": "adakv_budget_plan",
        "shadow": True,
        "quality_claim": False,
        "downloaded_bytes": 0,
        "num_heads": n,
        "total_budget": total_budget,
        "allocated_tokens": sum(alloc),
        "unused_budget": total_budget - sum(alloc),
        "min_per_head": min_per_head,
        "retained_mass_adaptive": retained_adaptive,
        "retained_mass_uniform": retained_uniform,
        "gain_vs_uniform": retained_adaptive - retained_uniform,
        "marginal_threshold": threshold,
        "next_marginal_max": next_max,
        "allocations": [
            {"head_id": parsed[i][0], "tokens": alloc[i],
             "retained_mass": prefixes[i][alloc[i]]}
            for i in range(n)
        ],
        "uniform_tokens": uniform,
    }
    validate_entry(plan, enabled=True)
    return plan


def validate_entry(entry: Any, *, enabled: Any = False) -> bool:
    """Fail-closed consistency check of a plan entry (no gains needed)."""
    _check_enabled(enabled)
    if not isinstance(entry, dict) or set(entry) != _ENTRY_KEYS:
        raise AdaKVError("entry keys do not match the plan schema")
    if entry["kind"] != "adakv_budget_plan":
        raise AdaKVError("entry kind mismatch")
    if entry["shadow"] is not True or entry["quality_claim"] is not False:
        raise AdaKVError("entry must be shadow with no quality claim")
    if entry["downloaded_bytes"] != 0 or isinstance(entry["downloaded_bytes"], bool):
        raise AdaKVError("downloaded_bytes must be exactly 0")
    for key in ("num_heads", "total_budget", "allocated_tokens",
                "unused_budget", "min_per_head"):
        if not _is_int(entry[key]) or entry[key] < 0:
            raise AdaKVError(f"{key} must be a non-negative int")
    if entry["num_heads"] == 0 or entry["num_heads"] > MAX_HEADS:
        raise AdaKVError("num_heads out of range")
    if entry["allocated_tokens"] + entry["unused_budget"] != entry["total_budget"]:
        raise AdaKVError("allocated + unused must equal total_budget")
    allocs, uniform = entry["allocations"], entry["uniform_tokens"]
    if not isinstance(allocs, list) or len(allocs) != entry["num_heads"]:
        raise AdaKVError("allocations must have one row per head")
    if (not isinstance(uniform, list) or len(uniform) != entry["num_heads"]
            or any(not _is_int(u) or u < entry["min_per_head"] for u in uniform)):
        raise AdaKVError("uniform_tokens inconsistent")
    if sum(uniform) != entry["allocated_tokens"]:
        raise AdaKVError("uniform baseline must spend the same tokens")
    seen: set[str] = set()
    retained = 0.0
    for row in allocs:
        if not isinstance(row, dict) or set(row) != {"head_id", "tokens", "retained_mass"}:
            raise AdaKVError("allocation row schema mismatch")
        if not isinstance(row["head_id"], str) or not row["head_id"] \
                or row["head_id"] in seen:
            raise AdaKVError("allocation head_id invalid or duplicated")
        seen.add(row["head_id"])
        if not _is_int(row["tokens"]) or row["tokens"] < entry["min_per_head"]:
            raise AdaKVError("allocation tokens below floor or not int")
        mass = row["retained_mass"]
        if (not isinstance(mass, (int, float)) or isinstance(mass, bool)
                or not math.isfinite(mass) or not 0.0 <= float(mass) <= 1.0 + 1e-9):
            raise AdaKVError("retained_mass out of range")
        retained += float(mass)
    if sum(row["tokens"] for row in allocs) != entry["allocated_tokens"]:
        raise AdaKVError("allocation tokens do not sum to allocated_tokens")
    for key in ("retained_mass_adaptive", "retained_mass_uniform",
                "gain_vs_uniform"):
        v = entry[key]
        if (not isinstance(v, (int, float)) or isinstance(v, bool)
                or not math.isfinite(v)):
            raise AdaKVError(f"{key} must be a finite number")
    if abs(retained / entry["num_heads"]
           - float(entry["retained_mass_adaptive"])) > 1e-9:
        raise AdaKVError("retained_mass_adaptive inconsistent with allocations")
    if abs(float(entry["gain_vs_uniform"]) - (float(entry["retained_mass_adaptive"])
           - float(entry["retained_mass_uniform"]))) > 1e-9:
        raise AdaKVError("gain_vs_uniform inconsistent")
    if float(entry["gain_vs_uniform"]) < -1e-9:
        raise AdaKVError("adaptive plan worse than uniform (impossible if optimal)")
    for key in ("marginal_threshold", "next_marginal_max"):
        v = entry[key]
        if v is not None and (not isinstance(v, (int, float))
                              or isinstance(v, bool) or not math.isfinite(v)
                              or not 0.0 <= float(v) <= 1.0):
            raise AdaKVError(f"{key} must be None or a mass in [0, 1]")
    if entry["marginal_threshold"] is not None \
            and entry["next_marginal_max"] is not None \
            and float(entry["next_marginal_max"]) \
            > float(entry["marginal_threshold"]) + _EPS:
        raise AdaKVError("optimality certificate violated")
    return True
