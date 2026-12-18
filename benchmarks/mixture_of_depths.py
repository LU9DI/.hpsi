"""Synthetic, labeled evidence for the MoD capacity planner (seed 83).

Pre-declared criteria (fixed before running; not moved if failed):
  C1 concentrated scores: retained_fraction >= 0.90 at
     compute_fraction <= 0.50.
  C2 DP retained_score >= uniform-baseline retained_score (same kept).
  C3 honest negative: flat scores -> DP gain over uniform == 0 and
     retained_fraction == compute_fraction (no free lunch claimed).

Router scores are synthetic declared proxies, NOT model quality.
No model, no download: downloaded_bytes=0.
"""
import json
import math
import random

from hpsi.mixture_of_depths import plan_mod

SEED = 83
N_LAYERS, N_TOKENS = 32, 256


def concentrated_layers():
    rng = random.Random(SEED)
    layers = []
    for j in range(N_LAYERS):
        # Layer peakiness varies: some layers care about few tokens
        # (small tau), others spread score mass widely (large tau).
        tau = 6.0 + (j % 8) * 14.0
        weight = 0.5 + (j % 5) * 0.4
        scores = [weight * math.exp(-i / tau) for i in range(N_TOKENS)]
        rng.shuffle(scores)
        layers.append({
            "layer_id": f"L{j}",
            "router_scores": scores,
            "min_keep": 8,
            "max_keep": N_TOKENS,
        })
    return layers


def main():
    layers = concentrated_layers()
    budget = (N_LAYERS * N_TOKENS) // 2
    plan = plan_mod(layers, budget, enabled=True)
    base = plan["uniform_baseline"]["retained_score"]

    flat = [{
        "layer_id": f"L{j}", "router_scores": [1.0] * N_TOKENS,
        "min_keep": 8, "max_keep": N_TOKENS,
    } for j in range(N_LAYERS)]
    flat_plan = plan_mod(flat, budget, enabled=True)
    flat_gain = flat_plan["retained_score"] - flat_plan["uniform_baseline"]["retained_score"]

    criteria = {
        "C1_retained>=0.90_at_compute<=0.50": (
            plan["retained_fraction"] >= 0.90 and plan["compute_fraction"] <= 0.50),
        "C2_dp>=uniform": plan["retained_score"] >= base,
        "C3_flat_no_gain": abs(flat_gain) < 1e-9 and abs(
            flat_plan["retained_fraction"] - flat_plan["compute_fraction"]) < 1e-9,
    }
    out = {
        "kind": "synthetic_benchmark",
        "seed": SEED,
        "downloaded_bytes": 0,
        "n_layers": N_LAYERS,
        "n_tokens": N_TOKENS,
        "budget": budget,
        "total_kept": plan["total_kept"],
        "compute_fraction": round(plan["compute_fraction"], 6),
        "retained_fraction": round(plan["retained_fraction"], 6),
        "uniform_retained_fraction": round(base / plan["total_score"], 6),
        "keeps_min": min(l["keep"] for l in plan["layers"]),
        "keeps_max": max(l["keep"] for l in plan["layers"]),
        "flat_gain_over_uniform": flat_gain,
        "criteria": criteria,
        "verdict": "PASS" if all(criteria.values()) else "FAIL",
        "note": "synthetic router-score proxy only; no quality/PPL/latency/7B claim",
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_mixture_of_depths.json", "w") as fh:
        json.dump(out, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
