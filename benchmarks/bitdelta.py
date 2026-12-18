"""Synthetic benchmark for the 1-bit fine-tune delta slice.

Pre-declared criteria (fixed before running):
  C1 apply_delta exact vs independent dense-decode oracle (diff <= 1e-12).
  C2 storage at group=128 <= 1.2 bits/weight.
  C3 Gaussian delta: rel. Frobenius error <= 0.65 (theory sqrt(1-2/pi)=0.603).
  C4 Laplace delta: rel. Frobenius error <= 0.75 (theory 1/sqrt(2)=0.707).
  C5 small-delta regime (sigma_delta = 2% of sigma_base): output rel. error
     vs the true tuned matvec <= 2%.
Negatives (must be reported, not gated as passes):
  N1 sparse delta (90% exact zeros): rel. error expected > 0.9 -- sign bits
     turn zeros into +-alpha; an exact sparse patch is the right tool there.
  N2 heavy-tail delta (1% of entries 100x): rel. error expected > 0.8.
  N3 tiny group (16): bits/weight = 2.0, no better than ternary packing.
All data synthetic, seeds fixed, downloaded_bytes=0.  No quality/PPL/
latency/7B claim: output error here is arithmetic on invented matrices.
"""

import json
import math
import random

from hpsi.bitdelta import BitDelta

ROWS, COLS = 64, 512


def make(rng, delta_fn, sigma_base=0.05):
    base = [[rng.gauss(0, sigma_base) for _ in range(COLS)]
            for _ in range(ROWS)]
    tuned = [[b + delta_fn(rng) for b in row] for row in base]
    return base, tuned


def oracle_y(entry, x):
    bits = bytes.fromhex(entry["sign_bits_hex"])
    ngroups = entry["cols"] // entry["group"]
    out = []
    for r in range(entry["rows"]):
        total = 0.0
        for c in range(entry["cols"]):
            alpha = entry["scales"][r * ngroups + c // entry["group"]]
            idx = r * entry["cols"] + c
            sign = 1 if (bits[idx >> 3] >> (idx & 7)) & 1 else -1
            total += (alpha * sign if alpha else 0.0) * x[c]
        out.append(total)
    return out


def main():
    rng = random.Random(20261218)
    x = [rng.gauss(0, 1) for _ in range(COLS)]
    results = {"synthetic": True, "downloaded_bytes": 0,
               "shape": [ROWS, COLS]}

    # Gaussian small delta: C1, C2, C3, C5
    base, tuned = make(rng, lambda r: r.gauss(0, 0.001))
    d = BitDelta.encode(base, tuned, group=128, enabled=True)
    diff = max(abs(a - b) for a, b in zip(d.apply_delta(x),
                                          oracle_y(d.to_entry(), x)))
    stats = d.error_stats(base, tuned)
    base_y = [math.fsum(b * v for b, v in zip(row, x)) for row in base]
    tuned_y = [math.fsum(t * v for t, v in zip(row, x)) for row in tuned]
    got_y = d.matvec_with_base(base_y, x)
    out_rel = (math.sqrt(math.fsum((a - b) ** 2
                                   for a, b in zip(got_y, tuned_y)))
               / math.sqrt(math.fsum(v * v for v in tuned_y)))
    results["gaussian"] = {
        "oracle_diff": diff, "bits_per_weight": d.bits_per_weight,
        "stored_bytes": d.stored_bytes,
        "rel_frobenius_error": stats["rel_frobenius_error"],
        "output_rel_error": out_rel,
    }

    # Laplace delta: C4
    base, tuned = make(rng, lambda r: r.expovariate(1 / 0.001)
                       * (1 if r.random() < 0.5 else -1))
    d = BitDelta.encode(base, tuned, group=128, enabled=True)
    results["laplace"] = {
        "rel_frobenius_error":
            d.error_stats(base, tuned)["rel_frobenius_error"]}

    # N1 sparse delta
    base, tuned = make(rng, lambda r: r.gauss(0, 0.001)
                       if r.random() < 0.1 else 0.0)
    d = BitDelta.encode(base, tuned, group=128, enabled=True)
    results["negative_sparse_90pct_zero"] = {
        "rel_frobenius_error":
            d.error_stats(base, tuned)["rel_frobenius_error"]}

    # N2 heavy-tail delta
    base, tuned = make(rng, lambda r: r.gauss(0, 0.1)
                       if r.random() < 0.01 else r.gauss(0, 0.001))
    d = BitDelta.encode(base, tuned, group=128, enabled=True)
    results["negative_heavy_tail"] = {
        "rel_frobenius_error":
            d.error_stats(base, tuned)["rel_frobenius_error"]}

    # N3 small group overhead + formula geometry (no model run)
    base, tuned = make(rng, lambda r: r.gauss(0, 0.001))
    d16 = BitDelta.encode(base, tuned, group=16, enabled=True)
    n = 3584 * 3584
    results["negative_group16_bits_per_weight"] = d16.bits_per_weight
    results["formula_3584x3584"] = {
        "delta_bytes_group128": n // 8 + 2 * (3584 * 3584 // 128),
        "fp16_delta_bytes": 2 * n,
        "note": "formula only; base must already be resident/shared",
    }

    g = results["gaussian"]
    criteria = {
        "C1_oracle_diff<=1e-12": g["oracle_diff"] <= 1e-12,
        "C2_bpw<=1.2": g["bits_per_weight"] <= 1.2,
        "C3_gaussian_rel<=0.65": g["rel_frobenius_error"] <= 0.65,
        "C4_laplace_rel<=0.75":
            results["laplace"]["rel_frobenius_error"] <= 0.75,
        "C5_output_rel<=0.02": g["output_rel_error"] <= 0.02,
        "N1_sparse_rel>0.9_as_expected":
            results["negative_sparse_90pct_zero"]
            ["rel_frobenius_error"] > 0.9,
        "N2_heavy_tail_rel>0.8_as_expected":
            results["negative_heavy_tail"]["rel_frobenius_error"] > 0.8,
    }
    results["criteria"] = criteria
    results["verdict"] = "PASSOU" if all(criteria.values()) else "FALHOU"
    print(json.dumps(results, indent=2))
    with open("benchmark_bitdelta.json", "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
