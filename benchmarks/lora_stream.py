"""Synthetic evidence only. No weights downloaded, no quality/latency claim."""
import json
import math
import random

from hpsi.lora_stream import LoRAStream, lora_memory_plan


def main():
    rng = random.Random(20261218)
    in_d = out_d = 512
    rank, alpha = 8, 16.0
    A = [[rng.gauss(0, 0.05) for _ in range(in_d)] for _ in range(rank)]
    B = [[rng.gauss(0, 0.05) for _ in range(rank)] for _ in range(out_d)]
    x = [rng.gauss(0, 1) for _ in range(in_d)]
    a_tiles = [(s, [row[s:s + 64] for row in A]) for s in range(0, in_d, 64)]
    b_tiles = [(s, B[s:s + 64]) for s in range(0, out_d, 64)]

    stream = LoRAStream(in_d, out_d, rank, alpha=alpha, enabled=True)
    got = stream.apply(x, iter(a_tiles), iter(b_tiles))
    h = [math.fsum(A[r][j] * x[j] for j in range(in_d)) for r in range(rank)]
    exp = [(alpha / rank) * math.fsum(B[i][r] * h[r] for r in range(rank))
           for i in range(out_d)]
    max_err = max(abs(g - e) for g, e in zip(got, exp))

    result = {
        "label": "synthetic",
        "downloaded_bytes": 0,
        "geometry": {"in_dim": in_d, "out_dim": out_d, "rank": rank,
                     "alpha": alpha, "a_tile_width": 64, "b_tile_height": 64},
        "max_abs_err_vs_dense_oracle": max_err,
        "stats": stream.stats,
        "plan_512": lora_memory_plan(in_d, out_d, rank),
        "plan_qwen_like_3584_rank16_formula_only": lora_memory_plan(3584, 3584, 16),
        "verdict": "PASSOU" if max_err < 1e-9 else "FALHOU",
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_lora_stream.json", "w") as f:
        json.dump(result, f, indent=2)
    assert result["verdict"] == "PASSOU"


if __name__ == "__main__":
    main()
