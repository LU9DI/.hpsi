"""Synthetic evidence for exact top-k tile pruning. No model, no download."""
import json
import math
import random

from hpsi.exact_topk_prune import (ExactTopkPruner, build_tile_meta,
                                   exact_topk_memory_plan)

VOCAB, DIM, TILE, K = 8192, 64, 256, 5


def run(rows, h):
    tiles = [build_tile_meta(s, rows[s:s + TILE])
             for s in range(0, VOCAB, TILE)]
    p = ExactTopkPruner(VOCAB, DIM, tiles, enabled=True)
    got = p.topk(h, K, lambda i: rows[tiles[i].start:
                                      tiles[i].start + tiles[i].count])
    logits = [(i, math.fsum(a * b for a, b in zip(h, r)))
              for i, r in enumerate(rows)]
    oracle = tuple(sorted(logits, key=lambda x: (-x[1], x[0]))[:K])
    return {
        "fetched_tiles": len(got.fetched_tiles),
        "total_tiles": len(tiles),
        "fetch_fraction": len(got.fetched_tiles) / len(tiles),
        "exact_vs_oracle": got.topk == oracle,
        "dense_materialized": got.dense_materialized,
    }


def main():
    rng = random.Random(42)
    h = [1.0] + [0.0] * (DIM - 1)
    # Clustered: only first tile can win; rest centroids far below.
    clustered = []
    for i in range(VOCAB):
        if i < TILE:
            clustered.append([rng.uniform(0, 1)]
                             + [rng.uniform(-0.1, 0.1)] * (DIM - 1))
        else:
            clustered.append([-5.0 + rng.uniform(-0.01, 0.01)]
                             + [rng.uniform(-0.01, 0.01)] * (DIM - 1))
    # Honest negative: isotropic random rows -> bounds loose, fetch all.
    isotropic = [[rng.gauss(0, 1) for _ in range(DIM)]
                 for _ in range(VOCAB)]
    h_iso = [rng.gauss(0, 1) for _ in range(DIM)]
    out = {
        "kind": "synthetic",
        "downloaded_bytes": 0,
        "geometry": {"vocab": VOCAB, "dim": DIM, "tile": TILE, "k": K},
        "clustered": run(clustered, h),
        "isotropic_negative": run(isotropic, h_iso),
        "formula_qwen_geometry_assumed": exact_topk_memory_plan(
            151936, 3584, 1024),
    }
    out["verdict"] = "PASSOU" if (
        out["clustered"]["exact_vs_oracle"]
        and out["isotropic_negative"]["exact_vs_oracle"]
        and out["clustered"]["fetch_fraction"] < 1.0) else "FALHOU"
    with open("benchmark_exact_topk_prune.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
