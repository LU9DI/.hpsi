"""Synthetic evidence for the AdaKV-style budget planner (seed 80).

No model, no download (downloaded_bytes=0). Per-head marginal gains are
synthetic exponentials normalised to mass 1: gain_j ~ exp(-j/tau).
Small tau = concentrated/local head, large tau = diffuse/retrieval head.

Pre-declared criteria (fixed before running):
  C1 adaptive >= uniform in every scenario (theorem under concavity;
     a violation would mean a planner bug).
  C2 heterogeneous heads at 10% budget: adaptive retained mass beats
     uniform by >= 0.05 absolute (the effect the slice exists for).
  C3 homogeneous heads: gain vs uniform <= 0.001 (no free lunch when
     heads are identical; reported as a negative, not hidden).
  C4 near-flat diffuse heads at 10% budget: retained mass within 0.02
     of the budget fraction (allocation cannot create mass).
"""

import json
import math
import random

from hpsi.adakv_budget import plan_budget

SEED = 80
HEADS = 128
CAP = 1024
FLOOR = 16


def make_heads(taus):
    heads = []
    for i, tau in enumerate(taus):
        raw = [math.exp(-j / tau) for j in range(CAP)]
        norm = sum(raw)
        heads.append({"head_id": f"head{i}",
                      "marginal_gains": [g / norm for g in raw]})
    return heads


def run(name, taus, fractions):
    heads = make_heads(taus)
    rows = []
    for frac in fractions:
        budget = int(frac * HEADS * CAP)
        plan = plan_budget(heads, budget, min_per_head=FLOOR, enabled=True)
        rows.append({
            "scenario": name, "budget_fraction": frac, "budget": budget,
            "retained_adaptive": round(plan["retained_mass_adaptive"], 6),
            "retained_uniform": round(plan["retained_mass_uniform"], 6),
            "gain_vs_uniform": round(plan["gain_vs_uniform"], 6),
            "tokens_min": min(a["tokens"] for a in plan["allocations"]),
            "tokens_max": max(a["tokens"] for a in plan["allocations"]),
        })
    return rows


def main():
    rng = random.Random(SEED)
    heterogeneous = [math.exp(rng.uniform(math.log(4), math.log(512)))
                     for _ in range(HEADS)]
    rows = []
    rows += run("heterogeneous_tau_4_512", heterogeneous, [0.05, 0.10, 0.25])
    rows += run("homogeneous_tau_64", [64.0] * HEADS, [0.05, 0.10, 0.25])
    rows += run("diffuse_flat_tau_100000", [100000.0] * HEADS, [0.10])
    rows += run("concentrated_tau_4", [4.0] * HEADS, [0.05, 0.10])

    het10 = next(r for r in rows if r["scenario"].startswith("hetero")
                 and r["budget_fraction"] == 0.10)
    hom = [r for r in rows if r["scenario"].startswith("homogeneous")]
    flat = next(r for r in rows if r["scenario"].startswith("diffuse"))
    criteria = {
        "C1_adaptive_ge_uniform_everywhere":
            all(r["gain_vs_uniform"] >= -1e-9 for r in rows),
        "C2_heterogeneous_10pct_gain_ge_0.05":
            het10["gain_vs_uniform"] >= 0.05,
        "C3_homogeneous_gain_le_0.001":
            all(abs(r["gain_vs_uniform"]) <= 0.001 for r in hom),
        "C4_flat_retained_within_0.02_of_fraction":
            abs(flat["retained_adaptive"] - 0.10) <= 0.02,
    }
    out = {
        "seed": SEED, "downloaded_bytes": 0, "heads": HEADS, "cap": CAP,
        "min_per_head": FLOOR, "rows": rows, "criteria": criteria,
        "all_criteria_pass": all(criteria.values()),
        "negatives": [
            "homogeneous heads: adaptive == uniform (gain ~0); the slice "
            "only helps when head concentration actually differs",
            "near-flat diffuse heads: retained mass tracks the budget "
            "fraction; allocation cannot create attention mass",
            "retained attention mass is a caller-supplied proxy, not "
            "measured output error/PPL; real per-head curves and quality "
            "validation need a model+corpus (gate, out of scope)",
            "floor min_per_head spends budget on concentrated heads "
            "regardless of marginal gain (sink/recent safety cost)",
        ],
    }
    with open("benchmark_adakv_budget.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
