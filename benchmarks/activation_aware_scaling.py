"""Synthetic evidence only. No model, no weights, downloaded_bytes=0.

Patterns are invented: Gaussian weights, a small salient-channel set
with 10x activation magnitude. Held-out x are fresh draws. The
'shifted' pattern permutes which channels are salient at test time
(calibration/test mismatch) -- the honest negative.
"""
import json
import random

from hpsi.activation_aware_scaling import ActivationAwareScaler

ROWS, COLS, SAMPLES = 128, 256, 100


def run(pattern, seed=11):
    rng = random.Random(seed)
    W = [[rng.gauss(0, 0.05) for _ in range(COLS)] for _ in range(ROWS)]
    if pattern == "uniform":
        a_cal = [1.0] * COLS
        a_test = [1.0] * COLS
    else:
        a_cal = [10.0 if rng.random() < 0.05 else 1.0 for _ in range(COLS)]
        if pattern == "salient":
            a_test = list(a_cal)
        elif pattern == "shifted":  # salient set moves after calibration
            a_test = list(a_cal)
            rng.shuffle(a_test)
        else:
            raise ValueError(pattern)
    sc = ActivationAwareScaler(enabled=True, bits=4, group_size=64)
    entry = sc.encode(W, a_cal)
    base = ActivationAwareScaler(enabled=True, bits=4, group_size=64,
                                 alpha=0.0).encode(W, a_cal)
    mse = mse0 = 0.0
    for _ in range(SAMPLES):
        x = [rng.gauss(0, aj) for aj in a_test]
        y = [sum(w * v for w, v in zip(row, x)) for row in W]
        mse += sum((u - v) ** 2 for u, v in zip(y, sc.matvec(entry, x)))
        mse0 += sum((u - v) ** 2 for u, v in zip(y, sc.matvec(base, x)))
    mse /= SAMPLES * ROWS
    mse0 /= SAMPLES * ROWS
    return {
        "pattern": pattern,
        "chosen_alpha": entry.alpha,
        "calibration_objective_ratio_vs_alpha0":
            entry.weighted_error / entry.baseline_weighted_error
            if entry.baseline_weighted_error else None,
        "held_out_mse_scaled": mse,
        "held_out_mse_alpha0": mse0,
        "held_out_mse_ratio": mse / mse0 if mse0 else None,
        "salient_channels_calibration": sum(1 for v in a_cal if v > 1),
        "byte_plan": ActivationAwareScaler.byte_plan(entry),
    }


def main():
    results = [run(p) for p in ("salient", "uniform", "shifted")]
    out = {
        "label": "synthetic, invented patterns; no model/weights",
        "downloaded_bytes": 0,
        "dense_materialized": 0,
        "shape": {"rows": ROWS, "cols": COLS, "bits": 4,
                  "group_size": 64, "held_out_samples": SAMPLES},
        "results": results,
        "verdict": "PASSOU" if results[0]["held_out_mse_ratio"] < 1.0
                   else "FALHOU",
    }
    with open("benchmark_activation_aware_scaling.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
