"""Synthetic evidence only (seed 82): declared summaries, no model."""
import json, random
from hpsi.cross_layer_sharing import CrossLayerSharingPlanner

rng = random.Random(82)
N, DIM, LAYER = 48, 16, 10 * 1024 * 1024
# Drifting cluster centers: adjacent layers similar, distant ones not.
centers = [[rng.gauss(0, 1) for _ in range(DIM)]]
for _ in range(N - 1):
    centers.append([c + rng.gauss(0, 0.35) for c in centers[-1]])
layers = [{"layer_id": f"L{i}", "stored_bytes": LAYER,
           "signature": "synthetic-block",
           "summary": [c + rng.gauss(0, 0.05) for c in centers[i]]}
          for i in range(N)]
adapter = 256 * 1024
budget = int(N * LAYER * 0.40)
e = CrossLayerSharingPlanner(enabled=True).plan(layers, budget, adapter)
out = {"seed": 82, "layers": N, "dim": DIM, "layer_bytes": LAYER,
       "adapter_bytes": adapter, "budget_bytes": budget,
       "no_share_bytes": e["no_share_bytes"],
       "stored_bytes": e["stored_bytes"], "saved_bytes": e["saved_bytes"],
       "saved_pct": round(100 * e["saved_bytes"] / e["no_share_bytes"], 2),
       "group_count": e["group_count"],
       "group_sizes": [len(g["layer_ids"]) for g in e["groups"]],
       "distortion_proxy": round(e["distortion"], 4),
       "uniform_baseline": {**e["uniform_baseline"],
                            "distortion": round(
                                e["uniform_baseline"]["distortion"], 4)},
       "frontier_points": len(e["frontier"]),
       "downloaded_bytes": 0}
print(json.dumps(out, indent=2))
with open("benchmark_cross_layer_sharing.json", "w") as fh:
    json.dump(out, fh, indent=2)
