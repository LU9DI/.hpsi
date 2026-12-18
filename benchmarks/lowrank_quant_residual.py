"""Synthetic, labelled benchmark. No weights, downloaded_bytes=0.

Compares plain groupwise int4 vs rank-r + int3 residual on (a) a
matrix with true low-rank structure + small noise and (b) full-rank
Gaussian noise (the honest negative). Byte plans are modelled
formulas, not measured file sizes; no latency or quality claim.
"""
import json
import math
import random

from hpsi.lowrank_quant_residual import LowRankQuantResidual, byte_plan


def structured(rows, cols, true_rank, noise, seed=7):
    rng = random.Random(seed)
    a = [[rng.gauss(0, 1) for _ in range(true_rank)] for _ in range(rows)]
    b = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(true_rank)]
    return [[sum(a[i][k] * b[k][j] for k in range(true_rank)) / math.sqrt(true_rank)
             + rng.gauss(0, noise) for j in range(cols)] for i in range(rows)]


def gaussian(rows, cols, seed=7):
    rng = random.Random(seed)
    return [[rng.gauss(0, 0.2) for _ in range(cols)] for _ in range(rows)]


def scenario(name, w):
    norm = math.sqrt(sum(v * v for r in w for v in r))
    plain = LowRankQuantResidual.encode(w, enabled=True, rank=0, bits=4, group_size=32)
    split = LowRankQuantResidual.encode(w, enabled=True, rank=6, bits=3, group_size=32, iterations=30)
    split_noalt = LowRankQuantResidual.encode(
        w, enabled=True, rank=6, bits=3, group_size=32, alternations=0)
    return {
        "scenario": name,
        "shape": [len(w), len(w[0])],
        "plain_int4": {"bytes": plain.byte_plan()["total_bytes"],
                       "rel_frobenius_error": plain.frobenius_error / norm},
        "rank6_int3_residual": {"bytes": split.byte_plan()["total_bytes"],
                                "rel_frobenius_error": split.frobenius_error / norm,
                                "effective_rank": split.rank},
        "rank6_int3_no_alternation_rel_err": split_noalt.frobenius_error / norm,
        "bytes_ratio_split_over_plain":
            split.byte_plan()["total_bytes"] / plain.byte_plan()["total_bytes"],
        "error_ratio_split_over_plain": split.frobenius_error / plain.frobenius_error,
        "dense_materialized": split.dense_materialized,
    }


def main():
    results = {
        "label": "synthetic only; invented matrices; no real weights; "
                 "no quality/latency claim",
        "downloaded_bytes": 0,
        "scenarios": [
            scenario("structured_rank4_plus_noise0.01", structured(192, 256, 4, 0.01)),
            scenario("structured_rank4_plus_noise0.10", structured(192, 256, 4, 0.10)),
            scenario("full_rank_gaussian_NEGATIVE", gaussian(192, 256)),
        ],
        "geometry_formula_3584x3584": {
            "plain_int4_g64": byte_plan(3584, 3584, 0, 4, 64),
            "rank16_int3_g64": byte_plan(3584, 3584, 16, 3, 64),
            "rank64_int3_g64": byte_plan(3584, 3584, 64, 3, 64),
            "fp16": {"total_bytes": 3584 * 3584 * 2},
        },
    }
    print(json.dumps(results, indent=2))
    with open("benchmark_lowrank_quant_residual.json", "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
