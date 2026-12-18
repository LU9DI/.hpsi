"""Synthetic benchmark for rounding-optimized quantization.

All data is invented locally (fixed seeds); downloaded_bytes=0. No
claim about real-model quality, perplexity, latency or 7B behaviour.
Activations are correlated (16 latent factors + noise), which is the
regime where joint rounding can cancel errors; that assumption is
part of the synthetic setup and is stated, not hidden.

Pre-declared criteria (fixed in this file before running):
  C1 decode/matvec exact vs dequantized oracle.
  C2 bits4 group64, 64x256, 512 calibration samples: calibration
     objective ratio (optimized/RTN) <= 0.60.
  C3 same setup: held-out output-MSE ratio <= 0.70.
  C4 bits3: held-out output-MSE ratio <= 0.70.
  C5 stored bytes optimized == RTN, and calibration objective never
     worse than RTN in every case run (monotone guarantee).
Reported negatives (not gated): weight-MSE ratio (expected > 1 --
output error is bought with weight error) and held-out ratio with
only 16 calibration samples (overfitting regime).
"""

import json
import math
import random

from hpsi.rounding_optimized_quant import decode_weights, encode, matvec

ROWS, COLS = 64, 256


def weights(seed=7):
    rng = random.Random(seed)
    channel_scale = [math.exp(rng.gauss(0.0, 0.7)) for _ in range(COLS)]
    return [
        [rng.gauss(0.0, channel_scale[c]) for c in range(COLS)] for _ in range(ROWS)
    ]


def activations(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        z = [rng.gauss(0, 1) for _ in range(16)]
        out.append(
            [
                sum(z[k] * math.sin((c + 1) * (k + 1)) for k in range(16)) / 4.0
                + 0.5 * rng.gauss(0, 1)
                for c in range(COLS)
            ]
        )
    return out


def output_mse(w, decoded, samples):
    total = 0.0
    for x in samples:
        for r in range(len(w)):
            exact = sum(w[r][c] * x[c] for c in range(COLS))
            approx = sum(decoded[r][c] * x[c] for c in range(COLS))
            total += (exact - approx) ** 2
    return total / (len(samples) * len(w))


def run_case(w, cal, held, bits):
    blob_opt, rep_opt = encode(w, calibration=cal, bits=bits, group_size=64, enabled=True)
    blob_rtn, rep_rtn = encode(
        w, calibration=cal, optimize=False, bits=bits, group_size=64, enabled=True
    )
    held_opt = output_mse(w, decode_weights(blob_opt, enabled=True), held)
    held_rtn = output_mse(w, decode_weights(blob_rtn, enabled=True), held)
    return {
        "calibration_objective_ratio": rep_opt["calibration_objective_final"]
        / rep_opt["calibration_objective_rtn"],
        "held_out_output_mse_ratio": held_opt / held_rtn,
        "weight_mse_ratio": rep_opt["weight_mse"] / rep_rtn["weight_mse"],
        "flips": rep_opt["flips"],
        "passes_used": rep_opt["passes_used"],
        "bytes_equal": len(blob_opt) == len(blob_rtn),
        "objective_never_worse": rep_opt["calibration_objective_final"]
        <= rep_opt["calibration_objective_rtn"],
        "total_bytes": len(blob_opt),
    }


def main():
    w = weights()
    cal = activations(512, 1)
    held = activations(512, 2)
    results = {}

    blob, _ = encode(w, calibration=cal, bits=4, group_size=64, enabled=True)
    decoded = decode_weights(blob, enabled=True)
    rng = random.Random(3)
    x = [rng.gauss(0, 1) for _ in range(COLS)]
    got = matvec(blob, x, enabled=True)
    max_err = max(
        abs(got[r] - sum(decoded[r][c] * x[c] for c in range(COLS)))
        for r in range(ROWS)
    )
    results["C1_max_matvec_err"] = max_err
    results["C1"] = max_err < 1e-9

    case4 = run_case(w, cal, held, 4)
    results["bits4"] = case4
    results["C2"] = case4["calibration_objective_ratio"] <= 0.60
    results["C3"] = case4["held_out_output_mse_ratio"] <= 0.70

    case3 = run_case(w, cal, held, 3)
    results["bits3"] = case3
    results["C4"] = case3["held_out_output_mse_ratio"] <= 0.70

    # Negative: tiny calibration (overfitting regime), reported only.
    tiny = run_case(w, activations(16, 4), held, 4)
    results["tiny_calibration_16_bits4"] = tiny

    results["C5"] = all(
        c["bytes_equal"] and c["objective_never_worse"]
        for c in (case4, case3, tiny)
    )
    results["downloaded_bytes"] = 0
    results["dense_materialized"] = 0
    results["all_pass"] = all(results[k] for k in ("C1", "C2", "C3", "C4", "C5"))
    print(json.dumps(results, indent=2, sort_keys=True))
    with open("benchmark_rounding_optimized_quant.json", "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
