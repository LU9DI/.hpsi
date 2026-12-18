"""Synthetic benchmark for Wanda N:M pruning. Invented data only.

DO NOT PUBLISH as evidence of real-model quality: weights/activations
are Gaussian inventions, downloaded_bytes=0, no model ran.
"""
import json
import math
import random

from hpsi.wanda_nm_prune import WandaNMPruner

ROWS, COLS, CAL, HELD = 64, 256, 256, 256


def rel_mse(p, entry, w, xs):
    num = den = 0.0
    for x in xs:
        ref = [sum(a * b for a, b in zip(row, x)) for row in w]
        got = p.matvec(entry, x)
        num += sum((a - b) ** 2 for a, b in zip(got, ref))
        den += sum(b * b for b in ref)
    return num / den


def norms_of(xs):
    return [math.sqrt(sum(x[j] ** 2 for x in xs)) for j in range(COLS)]


def scenario(rng, cal_sigma, dep_sigma):
    w = [[rng.gauss(0, 0.05) for _ in range(COLS)] for _ in range(ROWS)]
    cal = [[rng.gauss(0, s) for s in cal_sigma] for _ in range(CAL)]
    held = [[rng.gauss(0, s) for s in dep_sigma] for _ in range(HELD)]
    p = WandaNMPruner(enabled=True, n=2, m=4, bits=4)
    entries = {
        "wanda_2of4_int4": p.encode(w, norms_of(cal)),
        "magnitude_2of4_int4": p.encode_magnitude(w),
        "dense_int3": p.encode_dense(w, bits=3),
        "dense_int2": p.encode_dense(w, bits=2),
        "dense_int4": p.encode_dense(w, bits=4),
    }
    return {k: {"rel_mse": rel_mse(p, e, w, held),
                "stored_bytes": e.stored_bytes,
                "bits_per_weight": round(e.bits_per_weight, 3)}
            for k, e in entries.items()}


def main():
    rng = random.Random(20261218)
    skewed = [30.0 if j % 16 == 0 else 1.0 for j in range(COLS)]
    shifted = [30.0 if j % 16 == 8 else 1.0 for j in range(COLS)]
    uniform = [1.0] * COLS
    out = {
        "label": "SYNTHETIC invented Gaussian weights/activations; "
                 "no real model, no quality/perplexity/latency claim",
        "downloaded_bytes": 0,
        "dense_materialized": 0,
        "geometry": {"rows": ROWS, "cols": COLS,
                     "calibration": CAL, "held_out": HELD},
        "A_skewed_channels_x30_stable": scenario(rng, skewed, skewed),
        "B_uniform_channels_negative": scenario(rng, uniform, uniform),
        "C_shifted_channels_negative": scenario(rng, skewed, shifted),
        "D_geometry_formula_only_not_encoded": {
            "3584x3584_2of4_int4_bytes":
                (3584 * 1792 * 4 + 3584 * 896 * 3 + 7) // 8 + 4 * 3584,
            "3584x3584_dense_int4_bytes":
                (3584 * 3584 * 4 + 7) // 8 + 4 * 3584,
            "3584x3584_fp16_bytes": 3584 * 3584 * 2},
    }
    a = out["A_skewed_channels_x30_stable"]
    b = out["B_uniform_channels_negative"]
    c = out["C_shifted_channels_negative"]
    out["ratios"] = {
        "A_wanda_vs_magnitude_same_bytes":
            a["wanda_2of4_int4"]["rel_mse"] / a["magnitude_2of4_int4"]["rel_mse"],
        "A_wanda_vs_dense_int3_more_bytes":
            a["wanda_2of4_int4"]["rel_mse"] / a["dense_int3"]["rel_mse"],
        "B_wanda_vs_magnitude_uniform":
            b["wanda_2of4_int4"]["rel_mse"] / b["magnitude_2of4_int4"]["rel_mse"],
        "C_wanda_vs_magnitude_shifted":
            c["wanda_2of4_int4"]["rel_mse"] / c["magnitude_2of4_int4"]["rel_mse"],
    }
    out["verdict"] = ("PASS" if out["ratios"]["A_wanda_vs_magnitude_same_bytes"] < 0.5
                      and out["ratios"]["C_wanda_vs_magnitude_shifted"] > 1.0
                      else "FAIL")
    with open("benchmark_wanda_nm_prune.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
