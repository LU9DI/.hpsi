"""Synthetic evidence for the trellis-coded quantizer (seed 85).

No model, no download (downloaded_bytes=0). Criteria are declared
here BEFORE running and are not moved afterwards:

C1  Gaussian (truncated to the declared codebook range): TCQ MSE /
    equal-rate (6 bits/weight) scalar-baseline MSE <= 0.95.
C2  Exactness: decode round-trip reproduces the entry MSE, and the
    Viterbi optimum matches brute-force enumeration on a small
    sequence.
C3  Honest negatives: on values already on the baseline scalar
    grid the baseline MSE is 0 and TCQ MSE > 0; and the
    unconstrained fine codebook (7 bits/weight) beats TCQ on the
    Gaussian sample, i.e. the trellis constraint costs distortion
    versus spending one more bit.

Nothing here measures model quality, PPL, latency, or real weights.
"""

import itertools
import json
import random

from hpsi import trellis_coded_quant as tcq

STEP = 0.0625
N = 4096


def truncated(rng, gen, n, bound=3.9):
    out = []
    while len(out) < n:
        v = gen(rng)
        if -bound <= v <= bound:
            out.append(v)
    return out


def brute_force_mse(xs, step):
    best = None
    for bits in itertools.product((0, 1), repeat=len(xs)):
        state, total = 0, 0.0
        for x, b in zip(xs, bits):
            subset = ((state << 1) | b) % 4
            _, err = tcq._nearest_in_subset(x, step, subset)
            total += err
            state = ((state << 1) | b) & 3
        if best is None or total < best:
            best = total
    return best / len(xs)


def main():
    rng = random.Random(85)
    gauss = truncated(rng, lambda r: r.gauss(0.0, 1.0), N)
    laplace = truncated(
        rng,
        lambda r: r.expovariate(1.41421356) * (1 if r.random() < 0.5 else -1),
        N,
    )

    results = {}
    for name, xs in (("gaussian_truncated", gauss),
                     ("laplace_truncated", laplace)):
        entry = tcq.encode(xs, STEP, enabled=True)
        base = tcq.baseline_equal_rate_mse(xs, STEP, enabled=True)
        fine = tcq.unconstrained_fine_mse(xs, STEP, enabled=True)
        decoded = tcq.decode(entry["branch_bits"], entry["subset_indices"],
                             STEP, enabled=True)
        roundtrip_mse = sum((x - d) ** 2 for x, d in zip(xs, decoded)) / len(xs)
        results[name] = {
            "n": len(xs),
            "tcq_mse": entry["mse"],
            "baseline_equal_rate_mse": base,
            "ratio_tcq_over_baseline": entry["mse"] / base,
            "unconstrained_fine_mse_7bit": fine,
            "roundtrip_mse": roundtrip_mse,
            "bits_per_weight": entry["bits_per_weight"],
        }

    small = gauss[:8]
    small_entry = tcq.encode(small, STEP, enabled=True)
    brute = brute_force_mse(small, STEP)

    grid = [0.0, 2 * STEP] * 64
    grid_entry = tcq.encode(grid, STEP, enabled=True)
    grid_base = tcq.baseline_equal_rate_mse(grid, STEP, enabled=True)

    g = results["gaussian_truncated"]
    criteria = {
        "C1_gaussian_ratio_le_0.95": g["ratio_tcq_over_baseline"] <= 0.95,
        "C2_roundtrip_and_brute_force_exact": (
            abs(g["roundtrip_mse"] - g["tcq_mse"]) < 1e-12
            and abs(small_entry["mse"] - brute) < 1e-12
        ),
        "C3_honest_negatives": (
            grid_base == 0.0
            and grid_entry["mse"] > 0.0
            and g["unconstrained_fine_mse_7bit"] < g["tcq_mse"]
        ),
    }
    report = {
        "kind": "synthetic_benchmark_trellis_coded_quant",
        "seed": 85,
        "step": STEP,
        "downloaded_bytes": 0,
        "results": results,
        "brute_force_small": {"n": len(small), "tcq_mse": small_entry["mse"],
                              "brute_force_mse": brute},
        "baseline_grid_negative": {"baseline_mse": grid_base,
                                   "tcq_mse": grid_entry["mse"]},
        "criteria": criteria,
        "verdict": "PASS" if all(criteria.values()) else "FAIL",
        "claims": "synthetic MSE only; no quality/PPL/latency/real-weight claim",
    }
    with open("benchmark_trellis_coded_quant.json", "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
