"""Synthetic benchmark, labelled as such. downloaded_bytes=0.

Invented Gaussian weights (sigma=0.05), invented activations with a
few outlier channels (x30). Relative output MSE vs float reference.
No real model, no quality/perplexity/latency claim.
"""
import json
import random

from hpsi.smoothquant_w8a8 import SmoothQuantW8A8

R, C = 64, 128
rng = random.Random(44)
W = [[rng.gauss(0, 0.05) for _ in range(C)] for _ in range(R)]


def acts(n, outliers, scale=30.0):
    return [[rng.gauss(0, 1) * (scale if j in outliers else 1)
             for j in range(C)] for _ in range(n)]


def relerr(enc, entry, xs):
    num = den = 0.0
    for x in xs:
        ref = [sum(W[i][j] * x[j] for j in range(C)) for i in range(R)]
        got = enc.matvec(entry, x)
        num += sum((a - b) ** 2 for a, b in zip(ref, got))
        den += sum(a * a for a in ref)
    return num / den


cal = acts(256, {0, 1, 2, 3})
held = acts(256, {0, 1, 2, 3})
enc = SmoothQuantW8A8(enabled=True)
plain_err = relerr(enc, enc.encode_plain(W), held)
smooth_entry = enc.encode(W, calibration_activations=cal)
smooth_err = relerr(enc, smooth_entry, held)

alpha_sweep = {}
for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
    e = SmoothQuantW8A8(enabled=True, alpha=alpha)
    alpha_sweep[str(alpha)] = relerr(
        e, e.encode(W, calibration_activations=cal), held) / plain_err

bit_cases = {}
for wb, ab in ((4, 8), (8, 4), (4, 4)):
    e = SmoothQuantW8A8(enabled=True, weight_bits=wb, act_bits=ab)
    bit_cases[f"W{wb}A{ab}"] = relerr(
        e, e.encode(W, calibration_activations=cal), held) / relerr(
        e, e.encode_plain(W), held)

cal_uniform, held_uniform = acts(256, set()), acts(256, set())
uniform_ratio = relerr(enc, enc.encode(
    W, calibration_activations=cal_uniform), held_uniform) / relerr(
    enc, enc.encode_plain(W), held_uniform)

held_shifted = acts(256, {10, 11, 12, 13})
shifted_ratio = relerr(enc, smooth_entry, held_shifted) / relerr(
    enc, enc.encode_plain(W), held_shifted)

result = {
    "synthetic": True,
    "downloaded_bytes": 0,
    "shape": [R, C],
    "outlier_channels": 4,
    "outlier_scale": 30.0,
    "A_w8a8_alpha0.5_relerr": smooth_err,
    "A_plain_w8a8_relerr": plain_err,
    "A_ratio_smooth_over_plain": smooth_err / plain_err,
    "B_alpha_sweep_ratio": alpha_sweep,
    "C_lowbit_ratio_smooth_over_plain": bit_cases,
    "D_negative_no_outliers_ratio": uniform_ratio,
    "E_negative_shifted_outliers_ratio": shifted_ratio,
    "stored_bytes_smooth": smooth_entry.stored_bytes,
    "stored_bytes_plain": enc.encode_plain(W).stored_bytes,
    "stored_bytes_fp16": R * C * 2,
    "bits_per_weight_smooth": smooth_entry.bits_per_weight,
    "dense_materialized": smooth_entry.dense_materialized,
    "verdict": "PASS" if smooth_err < 0.35 * plain_err else "FAIL",
    "non_claims": [
        "synthetic invented data only; no real model ran",
        "no quality/perplexity/latency claim; Python reference",
        "gain requires outlier channels stable from calibration",
    ],
}
with open("benchmark_smoothquant_w8a8.json", "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result, indent=2))
