"""Synthetic, labeled evidence for E8 lattice quantization (seed 84).

Pre-declared criteria (fixed before running; not moved if failed):
  C1 Gaussian groups: mse_ratio E8/scalar (same scale, same lattice
     density) <= 0.92.
  C2 exactness: every emitted point is in E8 (parity/sum rule) and
     decode round-trip reproduces the reported MSE.
  C3 honest negative: weights already on the scalar grid with odd
     parity sum -> scalar MSE == 0 and E8 MSE > 0 (lattice can hurt);
     and an outlier beyond declared max_coord is refused fail-closed.

Synthetic weights only, NOT model quality/PPL/rate.  Same-scale MSE
is not a bit-rate claim: fixed-length lattice coordinates may cost
more bits than scalar codes; a real win needs entropy coding +
real-weight evaluation (gated).  No model/download: downloaded_bytes=0.
"""
import json
import random

from hpsi.e8_lattice_quant import (
    E8Error, decode_points2, quantize_e8_groups)

SEED = 84
N_GROUPS, SCALE, MAX_COORD = 2048, 0.5, 8.0


def main():
    rng = random.Random(SEED)
    groups = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(N_GROUPS)]
    e = quantize_e8_groups(groups, scale=SCALE, max_coord=MAX_COORD,
                           enabled=True)
    dec = decode_points2(e["points2"], SCALE, enabled=True)
    mse_rt = sum((a - b) ** 2 for g, d in zip(groups, dec)
                 for a, b in zip(g, d)) / (N_GROUPS * 8)
    membership_ok = all(len({c % 2 for c in p}) == 1 and sum(p) % 4 == 0
                        for p in e["points2"])
    max_abs_coord = max(abs(c) for p in e["points2"] for c in p) / 2 * SCALE

    grid = quantize_e8_groups([[SCALE] + [0.0] * 7], scale=SCALE,
                              max_coord=MAX_COORD, enabled=True)
    try:
        quantize_e8_groups([[100.0] + [0.0] * 7], scale=SCALE,
                           max_coord=MAX_COORD, enabled=True)
        outlier_refused = False
    except E8Error:
        outlier_refused = True

    criteria = {
        "C1_ratio<=0.92": e["mse_ratio_e8_over_scalar"] <= 0.92,
        "C2_exact_membership_roundtrip": membership_ok
            and abs(mse_rt - e["mse_e8"]) < 1e-12,
        "C3_honest_negative": grid["mse_scalar_same_scale"] == 0.0
            and grid["mse_e8"] > 0.0 and outlier_refused,
    }
    out = {
        "seed": SEED, "downloaded_bytes": 0, "synthetic": True,
        "n_groups": N_GROUPS, "scale": SCALE, "max_coord": MAX_COORD,
        "mse_e8": e["mse_e8"],
        "mse_scalar_same_scale": e["mse_scalar_same_scale"],
        "mse_ratio_e8_over_scalar": e["mse_ratio_e8_over_scalar"],
        "max_abs_decoded_coord": max_abs_coord,
        "grid_negative": {"mse_e8": grid["mse_e8"],
                          "mse_scalar": grid["mse_scalar_same_scale"]},
        "outlier_refused_fail_closed": outlier_refused,
        "criteria": criteria,
        "verdict": "PASS" if all(criteria.values()) else "FAIL",
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_e8_lattice_quant.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
