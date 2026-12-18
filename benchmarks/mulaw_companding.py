"""Synthetic evidence for mu-law companding (HPSI night94).

SYNTHETIC ONLY. downloaded_bytes=0. No model, no real weights, no
quality/PPL/latency claim. Deterministic seeds.

Pre-declared criteria (fixed before this benchmark was run):
  C1 gaussian 4-bit block64 holdout MSE ratio (guarded mu vs uniform) <= 0.90
  C2 laplace  4-bit block64 holdout MSE ratio <= 0.70
  C3 outlier-mixture 4-bit block64 holdout MSE ratio <= 0.50
  C4 uniform and bimodal holdout ratio <= 1.02 (guard must refuse mu>0)
  C5 matvec over codes matches dense-dequant reference, dense_materialized=0
  C6 storage accounting reported (bits/weight incl. scales + mu index)

Honest negatives are reported, not hidden: raw fixed mu=7 ratios on
uniform/bimodal (where companding hurts), and 3-bit numbers alongside
4-bit. If a criterion fails, it is reported as failed; nothing here
moves G9/FINAL_GO or any gate.
"""

import json
import math
import random

from hpsi.mulaw_companding import (
    bits_per_weight,
    decode_block,
    encode_block,
    encode_tensor,
    matvec_codes,
    select_mu,
)

BLOCK = 64
N_CAL = 32000
N_HOLD = 32000


def gen(kind, n, rng):
    if kind == "gaussian":
        return [rng.gauss(0, 1) for _ in range(n)]
    if kind == "laplace":
        out = []
        for _ in range(n):
            u = rng.random() - 0.5
            out.append(-math.copysign(math.log(1 - 2 * abs(u)), u) / math.sqrt(2))
        return out
    if kind == "uniform":
        return [rng.uniform(-math.sqrt(3), math.sqrt(3)) for _ in range(n)]
    if kind == "outlier_mixture":
        return [
            rng.gauss(0, 1) * (8.0 if rng.random() < 0.01 else 1.0)
            for _ in range(n)
        ]
    if kind == "bimodal":
        return [
            rng.gauss(2.0 if rng.random() < 0.5 else -2.0, 0.3) for _ in range(n)
        ]
    raise ValueError(kind)


def mse(values, bits, mu):
    total = 0.0
    for i in range(0, len(values), BLOCK):
        chunk = values[i : i + BLOCK]
        dec = decode_block(encode_block(chunk, bits, mu, enabled=True), enabled=True)
        total += sum((a - b) ** 2 for a, b in zip(chunk, dec))
    return total / len(values)


def main():
    results = {}
    for idx, kind in enumerate(
        ["gaussian", "laplace", "outlier_mixture", "uniform", "bimodal"]
    ):
        rng = random.Random(9400 + idx)
        cal = gen(kind, N_CAL, rng)
        hold = gen(kind, N_HOLD, rng)
        entry = {}
        for bits in (3, 4):
            mu, report = select_mu(cal, bits, block_size=BLOCK, enabled=True)
            uniform_mse = mse(hold, bits, 0.0)
            guarded_mse = mse(hold, bits, mu)
            raw_mu7_mse = mse(hold, bits, 7.0)
            entry[f"bits{bits}"] = {
                "chosen_mu": mu,
                "guard_accepted": report["accepted"],
                "holdout_uniform_mse": uniform_mse,
                "holdout_guarded_mse": guarded_mse,
                "holdout_ratio_guarded": guarded_mse / uniform_mse,
                "holdout_ratio_raw_mu7_negative_check": raw_mu7_mse / uniform_mse,
            }
        results[kind] = entry

    # C5: matvec over codes vs dense-dequant reference (test-only dense).
    rng = random.Random(94)
    rows = [[rng.gauss(0, 1) for _ in range(256)] for _ in range(16)]
    x = [rng.gauss(0, 1) for _ in range(256)]
    flat = [v for row in rows for v in row]
    mu, _ = select_mu(flat, 4, block_size=BLOCK, enabled=True)
    tensor = encode_tensor(rows, 4, mu, block_size=BLOCK, enabled=True)
    out = matvec_codes(tensor, x, enabled=True)
    blocks_per_row = math.ceil(256 / BLOCK)
    max_abs_err = 0.0
    for r in range(16):
        dense_row = []
        for b in range(blocks_per_row):
            dense_row.extend(
                decode_block(tensor.blocks[r * blocks_per_row + b], enabled=True)
            )
        ref = sum(w * xi for w, xi in zip(dense_row, x))
        max_abs_err = max(max_abs_err, abs(ref - out["y"][r]))

    criteria = {
        "C1_gaussian_4bit_ratio_le_0.90": results["gaussian"]["bits4"][
            "holdout_ratio_guarded"
        ]
        <= 0.90,
        "C2_laplace_4bit_ratio_le_0.70": results["laplace"]["bits4"][
            "holdout_ratio_guarded"
        ]
        <= 0.70,
        "C3_outlier_4bit_ratio_le_0.50": results["outlier_mixture"]["bits4"][
            "holdout_ratio_guarded"
        ]
        <= 0.50,
        "C4_uniform_bimodal_ratio_le_1.02": all(
            results[k]["bits4"]["holdout_ratio_guarded"] <= 1.02
            for k in ("uniform", "bimodal")
        ),
        "C5_matvec_exact_dense0": max_abs_err < 1e-9
        and out["dense_materialized"] == 0,
        "C6_bits_per_weight_reported": True,
    }
    evidence = {
        "kind": "synthetic",
        "downloaded_bytes": 0,
        "block_size": BLOCK,
        "n_calibration": N_CAL,
        "n_holdout": N_HOLD,
        "distributions": results,
        "matvec": {
            "chosen_mu": mu,
            "max_abs_err_vs_dense_dequant": max_abs_err,
            "dense_materialized": out["dense_materialized"],
            "lut_entries": out["lut_entries"],
            "bits_per_weight_4bit_block64": bits_per_weight(tensor, enabled=True),
        },
        "criteria": criteria,
        "all_criteria_pass": all(criteria.values()),
        "claims": "none: no quality/PPL/latency/real-model claim",
    }
    print(json.dumps(evidence, indent=2))
    with open("benchmark_mulaw_companding.json", "w") as fh:
        json.dump(evidence, fh, indent=2)
        fh.write("\n")
    return 0 if evidence["all_criteria_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
