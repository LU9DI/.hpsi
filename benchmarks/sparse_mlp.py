"""Synthetic benchmark for hpsi_sparse_mlp (night29). No downloads,
no model weights: seeded random matrices only. Reports clustered vs
scattered sparsity honestly (scattered sparsity saves ~nothing)."""

import json
import math
import random

from hpsi.sparse_mlp import SparseDownProj, sparse_mlp_memory_plan

rng = random.Random(20261218)
IN, OUT, BLOCK = 1024, 512, 64
W = [[rng.gauss(0, 0.05) for _ in range(IN)] for _ in range(OUT)]
CAM = tuple(max(abs(W[j][i]) for j in range(OUT)) for i in range(IN))


def oracle(h):
    return [math.fsum(W[j][i] * h[i] for i in range(IN))
            for j in range(OUT)]


def run(name, h, eps=0.0):
    s = SparseDownProj(IN, OUT, enabled=True, eps=eps,
                       col_abs_max=CAM if eps else None)
    plan = s.plan(h, BLOCK)
    tiles = []
    for b in plan.fetch_blocks:
        lo, hi = b * BLOCK, min((b + 1) * BLOCK, IN)
        tiles.append((b, [row[lo:hi] for row in W]))
    y = s.apply(h, plan, tiles)
    err = max(abs(a - b) for a, b in zip(y, oracle(h)))
    return {
        "case": name,
        "eps": eps,
        "blocks_total": IN // BLOCK,
        "blocks_fetched": len(plan.fetch_blocks),
        "fetch_fraction": plan.fetched_elements / plan.dense_elements,
        "certified_error_bound": plan.certified_error_bound,
        "actual_max_error": err,
        "bound_holds": err <= plan.certified_error_bound + 1e-12,
        "exact": plan.exact,
    }


# Clustered: 2 of 16 blocks active, rest exact zeros.
h_clustered = [0.0] * IN
for i in list(range(0, 128)):
    h_clustered[i] = rng.gauss(0, 1)
# Scattered: 90% exact zeros but spread over every block (honest negative).
h_scattered = [rng.gauss(0, 1) if rng.random() < 0.10 else 0.0
               for _ in range(IN)]
# Eps mode: small noise everywhere + 2 strong blocks.
h_eps = [rng.uniform(-0.005, 0.005) for _ in range(IN)]
for i in range(0, 128):
    h_eps[i] = rng.gauss(0, 1)

results = [
    run("clustered_exact_zeros", h_clustered),
    run("scattered_90pct_zeros", h_scattered),
    run("eps_0.01_small_noise", h_eps, eps=0.01),
]
report = {
    "synthetic": True,
    "downloaded_bytes": 0,
    "dense_materialized": 0,
    "geometry": {"in_dim": IN, "out_dim": OUT, "block_size": BLOCK},
    "results": results,
    "memory_plan_qwen25_7b_shape_formula_only":
        sparse_mlp_memory_plan(11008, 3584, 256),
    "verdict": "PASSOU" if all(r["bound_holds"] for r in results)
    else "FALHOU",
}
with open("benchmark_sparse_mlp.json", "w") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))
