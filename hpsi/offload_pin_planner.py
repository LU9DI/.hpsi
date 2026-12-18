"""Opt-in shadow planner: which layers to pin resident in VRAM under
CPU->GPU offload (FlexGen / partial-offload style), minimizing declared
transfer-stall proxy per decode token. Stdlib only, no model, no I/O.

Declared proxy (steady-state decode, layers visited in order, cyclic):
an unpinned layer i starts transferring ``prefetch_window`` layers before
use, so its stall is ``max(0, bytes_i / bandwidth - overlap_i)`` where
``overlap_i`` is the summed compute time of the previous W layers.
A pinned layer has stall 0. Bus contention between simultaneous
prefetches is NOT modelled: the proxy is a lower bound on real stall,
and the DP optimum is exact only for this proxy.

Selection is an exact 0/1 knapsack DP over capacity units
(``unit_bytes``); layer bytes must be exact multiples of the unit.
Baselines reported for honest comparison: pin-none, best contiguous
prefix (llama.cpp ``ngl``-style), largest-first greedy.

Opt-in strict (``enabled=True`` exactly) and fail-closed: any invalid
input raises ``OffloadPinError`` and no partial plan is returned.
Default behaviour of the repo is unchanged: nothing imports this module.
"""

import math

KIND = "hpsi_offload_pin_plan"
MAX_LAYERS = 512
MAX_CAPACITY_UNITS = 262144


class OffloadPinError(ValueError):
    pass


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and math.isfinite(v))


def _validate(layers, vram_budget_bytes, bandwidth_bytes_per_us,
              prefetch_window, unit_bytes, enabled):
    if enabled is not True:
        raise OffloadPinError("opt-in required: enabled=True exactly")
    if not isinstance(layers, list) or not layers:
        raise OffloadPinError("layers must be a non-empty list")
    if len(layers) > MAX_LAYERS:
        raise OffloadPinError("too many layers")
    if not _is_int(vram_budget_bytes) or vram_budget_bytes < 0:
        raise OffloadPinError("vram_budget_bytes must be int >= 0")
    if not _is_num(bandwidth_bytes_per_us) or bandwidth_bytes_per_us <= 0:
        raise OffloadPinError("bandwidth_bytes_per_us must be finite > 0")
    if not _is_int(prefetch_window) or prefetch_window < 0:
        raise OffloadPinError("prefetch_window must be int >= 0")
    if prefetch_window >= len(layers):
        raise OffloadPinError("prefetch_window must be < len(layers)")
    if not _is_int(unit_bytes) or unit_bytes <= 0:
        raise OffloadPinError("unit_bytes must be int > 0")
    if vram_budget_bytes // unit_bytes > MAX_CAPACITY_UNITS:
        raise OffloadPinError("capacity units exceed cap; raise unit_bytes")
    seen = set()
    for layer in layers:
        if not isinstance(layer, dict) or set(layer) != {
                "layer_id", "bytes", "compute_us"}:
            raise OffloadPinError("layer keys must be layer_id/bytes/compute_us")
        lid = layer["layer_id"]
        if not isinstance(lid, str) or not lid or lid in seen:
            raise OffloadPinError("layer_id must be unique non-empty str")
        seen.add(lid)
        if not _is_int(layer["bytes"]) or layer["bytes"] <= 0:
            raise OffloadPinError("bytes must be int > 0")
        if layer["bytes"] % unit_bytes:
            raise OffloadPinError("bytes must be a multiple of unit_bytes")
        if not _is_num(layer["compute_us"]) or layer["compute_us"] < 0:
            raise OffloadPinError("compute_us must be finite >= 0")


def layer_stalls(layers, bandwidth_bytes_per_us, prefetch_window):
    """Declared unpinned stall (us) per layer, in input order."""
    n = len(layers)
    stalls = []
    for i, layer in enumerate(layers):
        overlap = sum(layers[(i - k) % n]["compute_us"]
                      for k in range(1, prefetch_window + 1))
        stalls.append(max(0.0, layer["bytes"] / bandwidth_bytes_per_us
                          - overlap))
    return stalls


def _stall_of(pinned_idx, stalls):
    return sum(s for i, s in enumerate(stalls) if i not in pinned_idx)


def plan_pin_set(layers, vram_budget_bytes, bandwidth_bytes_per_us,
                 prefetch_window=1, unit_bytes=1048576, enabled=False):
    _validate(layers, vram_budget_bytes, bandwidth_bytes_per_us,
              prefetch_window, unit_bytes, enabled)
    stalls = layer_stalls(layers, bandwidth_bytes_per_us, prefetch_window)
    weights = [layer["bytes"] // unit_bytes for layer in layers]
    capacity = vram_budget_bytes // unit_bytes

    # Exact knapsack: maximize stall saved. Tie: prefer not pinning
    # (saves VRAM), via strict improvement only.
    dp = [0.0] * (capacity + 1)
    keep = []
    for i in range(len(layers)):
        row = [False] * (capacity + 1)
        w, v = weights[i], stalls[i]
        for c in range(capacity, w - 1, -1):
            cand = dp[c - w] + v
            if cand > dp[c] + 1e-12:
                dp[c] = cand
                row[c] = True
        keep.append(row)
    pinned, c = set(), capacity
    for i in range(len(layers) - 1, -1, -1):
        if keep[i][c]:
            pinned.add(i)
            c -= weights[i]

    # Baselines under the same budget.
    prefix, used = set(), 0
    for i, layer in enumerate(layers):
        if used + layer["bytes"] <= vram_budget_bytes:
            prefix.add(i)
            used += layer["bytes"]
        else:
            break
    greedy, used = set(), 0
    for i in sorted(range(len(layers)),
                    key=lambda j: (-layers[j]["bytes"], j)):
        if used + layers[i]["bytes"] <= vram_budget_bytes:
            greedy.add(i)
            used += layers[i]["bytes"]

    pinned_bytes = sum(layers[i]["bytes"] for i in pinned)
    return {
        "kind": KIND,
        "shadow": True,
        "downloaded_bytes": 0,
        "pinned_layer_ids": [layers[i]["layer_id"]
                             for i in sorted(pinned)],
        "pinned_bytes": pinned_bytes,
        "unused_budget_bytes": vram_budget_bytes - pinned_bytes,
        "stall_us_per_token": _stall_of(pinned, stalls),
        "baseline_stall_us": {
            "pin_none": _stall_of(set(), stalls),
            "contiguous_prefix": _stall_of(prefix, stalls),
            "largest_first": _stall_of(greedy, stalls),
        },
        "total_compute_us": sum(l["compute_us"] for l in layers),
    }


def validate_plan_entry(entry, layers, vram_budget_bytes,
                        bandwidth_bytes_per_us, prefetch_window=1,
                        unit_bytes=1048576):
    """Recompute and check a plan entry; raise OffloadPinError if corrupt."""
    _validate(layers, vram_budget_bytes, bandwidth_bytes_per_us,
              prefetch_window, unit_bytes, True)
    if not isinstance(entry, dict) or set(entry) != {
            "kind", "shadow", "downloaded_bytes", "pinned_layer_ids",
            "pinned_bytes", "unused_budget_bytes", "stall_us_per_token",
            "baseline_stall_us", "total_compute_us"}:
        raise OffloadPinError("entry keys mismatch")
    if entry["kind"] != KIND or entry["shadow"] is not True:
        raise OffloadPinError("kind/shadow mismatch")
    if entry["downloaded_bytes"] != 0 or isinstance(
            entry["downloaded_bytes"], bool):
        raise OffloadPinError("downloaded_bytes must be 0")
    ids = entry["pinned_layer_ids"]
    by_id = {l["layer_id"]: l for l in layers}
    if (not isinstance(ids, list) or len(set(ids)) != len(ids)
            or any(i not in by_id for i in ids)):
        raise OffloadPinError("pinned_layer_ids invalid")
    pinned_bytes = sum(by_id[i]["bytes"] for i in ids)
    if entry["pinned_bytes"] != pinned_bytes:
        raise OffloadPinError("pinned_bytes inconsistent")
    if pinned_bytes > vram_budget_bytes:
        raise OffloadPinError("pinned_bytes over budget")
    if entry["unused_budget_bytes"] != vram_budget_bytes - pinned_bytes:
        raise OffloadPinError("unused_budget_bytes inconsistent")
    stalls = layer_stalls(layers, bandwidth_bytes_per_us, prefetch_window)
    pinned_idx = {i for i, l in enumerate(layers)
                  if l["layer_id"] in set(ids)}
    if not _is_num(entry["stall_us_per_token"]) or abs(
            entry["stall_us_per_token"] - _stall_of(pinned_idx, stalls)) > 1e-6:
        raise OffloadPinError("stall_us_per_token inconsistent")
    if not _is_num(entry["total_compute_us"]) or abs(
            entry["total_compute_us"]
            - sum(l["compute_us"] for l in layers)) > 1e-6:
        raise OffloadPinError("total_compute_us inconsistent")
    base = entry["baseline_stall_us"]
    if not isinstance(base, dict) or set(base) != {
            "pin_none", "contiguous_prefix", "largest_first"}:
        raise OffloadPinError("baseline keys mismatch")
    for v in base.values():
        if not _is_num(v) or v < entry["stall_us_per_token"] - 1e-6:
            raise OffloadPinError("baseline below claimed optimum")
    return True
