"""Synthetic, labelled evidence for night65. No model, downloaded_bytes=0."""
import json
import random

from hpsi.quant_bias_correction import (
    BiasCorrectionConfig,
    corrected_bias,
    estimate_activation_mean,
    output_error_stats,
    symmetric_quantize_rows,
)

CFG = BiasCorrectionConfig(enabled=True, max_abs_correction=10.0)


def scenario(mu_val, eval_mu=None, seed=7, rows=32, cols=64, n=600, sd=0.5):
    rng = random.Random(seed)
    w = [[rng.gauss(0, 0.3) for _ in range(cols)] for _ in range(rows)]
    bias = [rng.gauss(0, 0.1) for _ in range(rows)]
    calib = [[rng.gauss(mu_val, sd) for _ in range(cols)] for _ in range(n)]
    ev = [[rng.gauss(mu_val if eval_mu is None else eval_mu, sd)
           for _ in range(cols)] for _ in range(n)]
    mu = estimate_activation_mean(calib, CFG)
    out = {}
    for bits in (2, 3, 4, 8):
        wq = symmetric_quantize_rows(w, bits)
        bc = corrected_bias(bias, w, wq, mu, CFG)
        before = output_error_stats(w, wq, bias, bias, ev)
        after = output_error_stats(w, wq, bias, bc, ev)
        out[f"bits{bits}"] = {
            "mse_before": before["mse"], "mse_after": after["mse"],
            "mse_reduction_pct": 100.0 * (1 - after["mse"] / before["mse"])
            if before["mse"] else 0.0,
            "mean_abs_mean_err_before": before["mean_abs_mean_error"],
            "mean_abs_mean_err_after": after["mean_abs_mean_error"],
            "max_abs_correction": max(abs(a - b) for a, b in zip(bc, bias)),
        }
    return out


if __name__ == "__main__":
    result = {
        "evidence": "SYNTHETIC ONLY (seeded gauss weights/activations); "
                    "no real model, no PPL/quality/latency claim",
        "downloaded_bytes": 0,
        "shape": "32x64, calib/eval n=600, activation sd=0.5",
        "biased_activations_mu_0.8": scenario(0.8),
        "zero_mean_mu_0_NEGATIVE_no_gain_expected": scenario(0.0),
        "drift_calib_0.8_eval_-0.8_NEGATIVE_correction_hurts": scenario(0.8, eval_mu=-0.8),
        "runtime_cost": "zero extra ops at inference: corrected bias replaces "
                        "original bias; weights/codec untouched",
        "storage_cost": "one float per output channel (the bias already exists)",
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_quant_bias_correction.json", "w") as f:
        json.dump(result, f, indent=2)
