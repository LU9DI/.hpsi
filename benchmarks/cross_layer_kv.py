"""Synthetic evidence for cross-layer KV sharing (labelled, no download).

Criteria declared before measurement:
C1 correlated adjacent pairs (shared base + 5% noise) at budget 0.10:
   all 14 pairs accepted, stored_ratio == 0.5, max certificate <= 0.10.
C2 uncorrelated independent layers at budget 0.10: 0 pairs accepted,
   stored_ratio == 1.0 (honest negative: no saving, no forced merge).
C3 mixed (half the pairs correlated): exactly the correlated pairs
   accepted, stored_ratio == 0.75.
C4 identical layers at budget 0.0: all pairs, certificates exactly 0.
No timing, quality, PPL, latency or real-model claim is made.
"""

import json
import random

from hpsi.cross_layer_kv import bytes_accounting, plan_cross_layer_kv

LAYERS, TOKENS, DIM, BUDGET = 28, 128, 128, 0.10


def mat(rng, base=None, noise=0.0):
    if base is None:
        return [[rng.gauss(0.0, 1.0) for _ in range(DIM)] for _ in range(TOKENS)]
    return [
        [x + rng.gauss(0.0, noise) for x in row] for row in base
    ]


def scenario(name, layers, budget):
    plan = plan_cross_layer_kv(layers, enabled=True, max_rel_error=budget)
    orig_b, stored_b = bytes_accounting(plan, bytes_per_element=2)
    return {
        "scenario": name,
        "layers": len(layers),
        "budget": budget,
        "shared_pairs": len(plan.shared_pairs),
        "stored_ratio": plan.stored_ratio,
        "max_certificate": max(plan.certificates),
        "original_bytes_fp16_assumed": orig_b,
        "stored_bytes_fp16_assumed": stored_b,
    }


def main():
    rng = random.Random(20261218)
    correlated, mixed = [], []
    for p in range(LAYERS // 2):
        bk, bv = mat(rng), mat(rng)
        pair = [
            (mat(rng, bk, 0.05), mat(rng, bv, 0.05)),
            (mat(rng, bk, 0.05), mat(rng, bv, 0.05)),
        ]
        correlated.extend(pair)
        if p % 2 == 0:
            mixed.extend(pair)
        else:
            mixed.extend([(mat(rng), mat(rng)), (mat(rng), mat(rng))])
    uncorrelated = [(mat(rng), mat(rng)) for _ in range(LAYERS)]
    identical = [correlated[0]] * LAYERS

    results = [
        scenario("correlated_pairs_noise5pct", correlated, BUDGET),
        scenario("uncorrelated_independent", uncorrelated, BUDGET),
        scenario("mixed_half_correlated", mixed, BUDGET),
        scenario("identical_budget0", identical, 0.0),
    ]
    checks = {
        "C1": results[0]["shared_pairs"] == 14
        and results[0]["stored_ratio"] == 0.5
        and results[0]["max_certificate"] <= BUDGET,
        "C2": results[1]["shared_pairs"] == 0
        and results[1]["stored_ratio"] == 1.0,
        "C3": results[2]["shared_pairs"] == 7
        and results[2]["stored_ratio"] == 0.75,
        "C4": results[3]["shared_pairs"] == 14
        and results[3]["max_certificate"] == 0.0,
    }
    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "seed": 20261218,
        "shape_per_layer_K_and_V": [TOKENS, DIM],
        "criteria_declared_in_script": ["C1", "C2", "C3", "C4"],
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "results": results,
        "non_claims": [
            "no quality/PPL/latency/real-model claim",
            "certificate covers only the measured synthetic tensors",
            "real adjacent-layer KV similarity is unmeasured (gate)",
        ],
    }
    with open("benchmark_cross_layer_kv.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
