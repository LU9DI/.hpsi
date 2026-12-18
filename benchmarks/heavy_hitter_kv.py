"""Synthetic benchmark: heavy-hitter vs positional sink+recent window.

SYNTHETIC ONLY -- invented attention patterns, no model, no weights,
downloaded_bytes=0. Numbers describe bookkeeping on these patterns,
not quality/perplexity/latency of any real model.
"""
import json
import random

from hpsi.heavy_hitter_kv import HeavyHitterKVPolicy

T, CAP, SINK, RECENT = 4096, 256, 4, 64


def positional_keep(t):
    keep = set(range(min(SINK, t + 1))) | set(range(max(0, t - RECENT + 1), t + 1))
    # fill remaining slots with the newest non-recent positions (best
    # case for a positional window of the same capacity)
    p = t - RECENT
    while len(keep) < CAP and p >= 0:
        keep.add(p)
        p -= 1
    return keep


def run(pattern):
    rng = random.Random(42)
    pol = HeavyHitterKVPolicy(capacity=CAP, sink_size=SINK, recent_size=RECENT)
    needle = 100
    for pos in range(T):
        if pattern == "needle":
            masses = {p: 0.01 for p in pol.retained}
            if needle in pol.retained and pos >= needle:
                masses[needle] = 0.5
        elif pattern == "uniform":
            masses = {p: 1.0 / max(1, len(pol.retained)) for p in pol.retained}
        else:  # zipf-ish random hot set
            masses = {p: rng.random() ** 4 for p in pol.retained}
        pol.step(pos, masses)
    return {
        "pattern": pattern,
        "retained": len(pol.retained),
        "evicted_count": pol.evicted_count,
        "evicted_mass_fraction_hh": round(pol.evicted_mass_fraction, 6),
        "needle_retained_hh": needle in pol.retained,
        "needle_retained_positional": needle in positional_keep(T - 1),
        "score_entries": pol.score_entries,
    }


if __name__ == "__main__":
    print(json.dumps({
        "synthetic": True, "downloaded_bytes": 0,
        "T": T, "capacity": CAP, "sink": SINK, "recent": RECENT,
        "results": [run(p) for p in ("needle", "uniform", "zipf")],
    }, indent=2))
