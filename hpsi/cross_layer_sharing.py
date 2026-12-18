"""Opt-in/shadow cross-layer parameter-sharing planner (stdlib only).

Partitions an ordered layer stack into contiguous groups; each group
stores ONE representative layer's weights (ALBERT/recursive-transformer
style sharing) plus an optional declared per-shared-layer adapter.
Exact DP over group count gives the Pareto frontier of
(stored_bytes, declared distortion proxy), where distortion is the sum
of squared distances between declared per-layer summary vectors and
their group medoid. The proxy is declared input, NOT measured quality:
no PPL/quality/latency claim. Planner only: moves no weights, runs no
model, downloads nothing. Nothing imports this module by default.
"""
import math

KIND = "hpsi_cross_layer_sharing_plan_v1"
MAX_LAYERS = 128
MAX_DIM = 64
_KEYS = {"layer_id", "stored_bytes", "signature", "summary"}


class SharingError(ValueError):
    pass


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _validate(layers, budget, adapter):
    if not _is_int(budget) or budget <= 0:
        raise SharingError("budget must be a positive int")
    if not _is_int(adapter) or adapter < 0:
        raise SharingError("adapter_bytes must be a non-negative int")
    if not isinstance(layers, (list, tuple)) or not 1 <= len(layers) <= MAX_LAYERS:
        raise SharingError("layers must be a list of 1..128 entries")
    seen, dim, out = set(), None, []
    for ly in layers:
        if not isinstance(ly, dict) or set(ly) != _KEYS:
            raise SharingError("layer keys must be exactly %s" % sorted(_KEYS))
        lid, sig = ly["layer_id"], ly["signature"]
        if not isinstance(lid, str) or not lid or lid in seen:
            raise SharingError("layer_id must be unique non-empty str")
        if not isinstance(sig, str) or not sig:
            raise SharingError("signature must be non-empty str")
        if not _is_int(ly["stored_bytes"]) or ly["stored_bytes"] <= 0:
            raise SharingError("stored_bytes must be a positive int")
        s = ly["summary"]
        if not isinstance(s, (list, tuple)) or not 1 <= len(s) <= MAX_DIM:
            raise SharingError("summary must be 1..64 numbers")
        if dim is None:
            dim = len(s)
        elif len(s) != dim:
            raise SharingError("summary dims must match")
        vals = []
        for v in s:
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v):
                raise SharingError("summary values must be finite numbers")
            vals.append(float(v))
        seen.add(lid)
        out.append({"layer_id": lid, "stored_bytes": ly["stored_bytes"],
                    "signature": sig, "summary": vals})
    return out


def _group(layers, i, j, adapter):
    """Group layers[i:j] or None if signature/bytes differ inside."""
    head = layers[i]
    for ly in layers[i + 1:j]:
        if ly["signature"] != head["signature"] \
                or ly["stored_bytes"] != head["stored_bytes"]:
            return None
    best = None  # (distortion, rep_index); tie -> earliest representative
    for r in range(i, j):
        d = 0.0
        for k in range(i, j):
            d += sum((a - b) ** 2 for a, b in
                     zip(layers[k]["summary"], layers[r]["summary"]))
        if best is None or d < best[0]:
            best = (d, r)
    stored = head["stored_bytes"] + adapter * (j - i - 1)
    return stored, best[0], best[1]


class CrossLayerSharingPlanner:
    def __init__(self, enabled=False):
        if enabled is not True and enabled is not False:
            raise SharingError("enabled must be exactly True or False")
        self.enabled = enabled

    def plan(self, layers, max_stored_bytes, adapter_bytes_per_shared_layer=0):
        if self.enabled is not True:
            raise SharingError("planner disabled (opt-in required)")
        layers = _validate(layers, max_stored_bytes,
                           adapter_bytes_per_shared_layer)
        n, adapter = len(layers), adapter_bytes_per_shared_layer
        grp = [[_group(layers, i, j, adapter) if j > i else None
                for j in range(n + 1)] for i in range(n)]
        # dp[g][j] = (distortion, stored, prev_i) min distortion partition
        # of first j layers into g groups; tie -> less stored, then later cut.
        INF = (math.inf, math.inf, -1)
        dp = [[INF] * (n + 1) for _ in range(n + 1)]
        dp[0][0] = (0.0, 0, -1)
        for g in range(1, n + 1):
            for j in range(g, n + 1):
                for i in range(g - 1, j):
                    prev, cell = dp[g - 1][i], grp[i][j]
                    if prev[2] == -1 and not (g == 1 and i == 0):
                        continue
                    if cell is None or prev[0] == math.inf:
                        continue
                    cand = (prev[0] + cell[1], prev[1] + cell[0], i)
                    if cand[:2] < dp[g][j][:2]:
                        dp[g][j] = cand
        frontier = [{"groups": g, "stored_bytes": dp[g][n][1],
                     "distortion": dp[g][n][0]}
                    for g in range(1, n + 1) if dp[g][n][0] < math.inf]
        feasible = [f for f in frontier
                     if f["stored_bytes"] <= max_stored_bytes]
        if not feasible:
            raise SharingError("no sharing plan fits the stored-bytes budget")
        chosen = min(feasible, key=lambda f: (f["distortion"],
                                              f["stored_bytes"], f["groups"]))
        g, j, groups = chosen["groups"], n, []
        while g > 0:
            i = dp[g][j][2]
            stored, dist, rep = grp[i][j]
            groups.append({
                "representative_id": layers[rep]["layer_id"],
                "layer_ids": [ly["layer_id"] for ly in layers[i:j]],
                "stored_bytes": stored, "distortion": dist})
            g, j = g - 1, i
        groups.reverse()
        no_share = sum(ly["stored_bytes"] for ly in layers)
        # Baseline: uniform contiguous chunks with the chosen group count
        # (invalid if a chunk mixes signatures -> reported as None).
        base, gcount = None, chosen["groups"]
        bounds = [round(i * n / gcount) for i in range(gcount + 1)]
        chunks = [grp[i][j] for i, j in zip(bounds, bounds[1:])]
        if all(c is not None for c in chunks):
            base = {"stored_bytes": sum(c[0] for c in chunks),
                    "distortion": sum(c[1] for c in chunks),
                    "groups": len(chunks)}
        return {
            "kind": KIND, "shadow": True, "downloaded_bytes": 0,
            "layer_count": n, "budget_bytes": max_stored_bytes,
            "adapter_bytes_per_shared_layer": adapter,
            "groups": groups, "group_count": chosen["groups"],
            "stored_bytes": chosen["stored_bytes"],
            "distortion": chosen["distortion"],
            "no_share_bytes": no_share,
            "saved_bytes": no_share - chosen["stored_bytes"],
            "frontier": frontier, "uniform_baseline": base,
        }

    def verify_entry(self, entry, layers, max_stored_bytes,
                     adapter_bytes_per_shared_layer=0):
        if not isinstance(entry, dict) or entry.get("kind") != KIND \
                or entry.get("shadow") is not True \
                or entry.get("downloaded_bytes") != 0:
            raise SharingError("entry header invalid")
        if entry != self.plan(layers, max_stored_bytes,
                              adapter_bytes_per_shared_layer):
            raise SharingError("entry does not match recomputed plan")
        return True
