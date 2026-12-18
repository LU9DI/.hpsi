"""Synthetic benchmark for dynamic per-token activation quantization.

All data is invented locally (fixed seeds); downloaded_bytes=0. No
claim about real-model quality, perplexity, latency or 7B behaviour.
Activations are synthetic with the declared premise of this slice:
bulk ~N(0,1) per token (token scale lognormal), ~1% of channels are
outliers ~N(0,25). That premise is part of the setup, not hidden.

Pre-declared criteria (fixed in this file before running):
  C1 decode exact; matvec matches dequantized oracle (err < 1e-9).
  C2 dim=1024, 192 tokens, bits8/group64/outliers=10: mean MSE ratio
     vs per-token int8 minmax (no outliers, no clip) <= 0.05.
  C3 stored bytes <= 0.56 * fp16 bytes and <= 1.10 * int8-minmax bytes.
  C4 dynamic vs static: static int8 scale calibrated on separate
     tokens, test tokens scaled x4: MSE ratio dynamic/static <= 0.20.
  C5 certificate: |matvec error| <= Cauchy-Schwarz bound on every
     sampled row/token, and exact_mse matches recomputation.
Reported negatives (not gated): no-outlier Gaussian tokens (side
channel is pure byte overhead there), bits4 variant, misspecified
outlier budget (5% true outliers, budget 10/1024), tight-tolerance
certificate rejection rate.
"""

import json
import math
import random

from hpsi.dynamic_activation_quant import (
    DynamicActivationQuantError,
    decode,
    dequantize,
    encode,
    matvec,
    quantize_activation,
)

E = {"enabled": True}
DIM, TOKENS, OUTLIERS = 1024, 192, 10


def make_tokens(n, seed, outlier_frac=0.01, outlier_scale=25.0, scale_mult=1.0):
    rng = random.Random(seed)
    k = round(DIM * outlier_frac)
    out = []
    for _ in range(n):
        tok_scale = math.exp(rng.gauss(0, 0.5)) * scale_mult
        x = [rng.gauss(0, tok_scale) for _ in range(DIM)]
        for i in rng.sample(range(DIM), k):
            x[i] = rng.gauss(0, outlier_scale * tok_scale)
        out.append(x)
    return out


def minmax_mse(x, bits):
    qmax = (1 << (bits - 1)) - 1
    scale = max(abs(v) for v in x) / qmax
    if scale == 0:
        return 0.0
    return sum((max(-qmax, min(qmax, round(v / scale))) * scale - v) ** 2
               for v in x) / len(x)


def mean(v):
    return sum(v) / len(v)


def main():
    tokens = make_tokens(TOKENS, seed=58)
    ours = [quantize_activation(x, bits=8, group_size=64,
                                outlier_count=OUTLIERS, **E) for x in tokens]
    mse_ours = mean([q.exact_mse for q in ours])
    mse_int8 = mean([minmax_mse(x, 8) for x in tokens])
    mse_int4 = mean([minmax_mse(x, 4) for x in tokens])
    stored = mean([q.stored_bytes for q in ours])
    fp16_bytes, int8_bytes = DIM * 2, DIM + 4

    # C1 + C5 on a sample
    rng = random.Random(7)
    W = [[rng.gauss(0, 0.03) for _ in range(DIM)] for _ in range(24)]
    max_matvec_err, bound_violations, mse_mismatch = 0.0, 0, 0.0
    for x, q in list(zip(tokens, ours))[:16]:
        r = decode(encode(q, **E), **E)
        assert dequantize(r, **E) == dequantize(q, **E)
        deq = dequantize(q, **E)
        mse_mismatch = max(mse_mismatch, abs(
            q.exact_mse - sum((a - b) ** 2 for a, b in zip(deq, x)) / DIM))
        res = matvec(W, q, **E)
        for row, y, bound in zip(W, res.values, res.error_bounds):
            oracle = sum(w * d for w, d in zip(row, deq))
            exact = sum(w * v for w, v in zip(row, x))
            max_matvec_err = max(max_matvec_err, abs(y - oracle))
            if abs(y - exact) > bound + 1e-9:
                bound_violations += 1

    # C4 static scale, shifted test tokens
    calib = make_tokens(64, seed=101)
    static_scale = max(max(abs(v) for v in x) for x in calib) / 127
    shifted = make_tokens(64, seed=202, scale_mult=4.0)
    mse_static = mean([
        sum((max(-127, min(127, round(v / static_scale))) * static_scale - v) ** 2
             for v in x) / DIM for x in shifted])
    mse_dyn_shifted = mean([
        quantize_activation(x, bits=8, group_size=64,
                            outlier_count=OUTLIERS, **E).exact_mse
        for x in shifted])

    # Negatives / ablations
    gauss = make_tokens(64, seed=303, outlier_frac=0.0)
    gauss_ours = [quantize_activation(x, bits=8, group_size=64,
                                      outlier_count=OUTLIERS, **E) for x in gauss]
    neg_gauss = {
        "mse_ratio_vs_int8_minmax": mean([q.exact_mse for q in gauss_ours])
        / mean([minmax_mse(x, 8) for x in gauss]),
        "byte_overhead_vs_int8": mean([q.stored_bytes for q in gauss_ours])
        / int8_bytes,
    }
    bits4 = [quantize_activation(x, bits=4, group_size=64,
                                 outlier_count=OUTLIERS, **E) for x in tokens]
    heavy = make_tokens(64, seed=404, outlier_frac=0.05)
    neg_heavy_ratio = mean([
        quantize_activation(x, bits=8, group_size=64,
                            outlier_count=OUTLIERS, **E).exact_mse
        for x in heavy]) / mean([minmax_mse(x, 8) for x in heavy])
    rejected = 0
    for x in tokens:
        try:
            quantize_activation(x, bits=8, group_size=64,
                                outlier_count=OUTLIERS, max_l2_error=0.05, **E)
        except DynamicActivationQuantError:
            rejected += 1

    result = {
        "synthetic": True, "downloaded_bytes": 0, "dim": DIM,
        "tokens": TOKENS, "outlier_budget": OUTLIERS,
        "mse_ours_bits8": mse_ours, "mse_int8_minmax": mse_int8,
        "mse_int4_minmax": mse_int4,
        "mse_ratio_vs_int8_minmax": mse_ours / mse_int8,
        "stored_bytes_mean": stored, "fp16_bytes": fp16_bytes,
        "int8_minmax_bytes": int8_bytes,
        "bytes_ratio_vs_fp16": stored / fp16_bytes,
        "bytes_ratio_vs_int8": stored / int8_bytes,
        "static_shifted_mse_ratio_dynamic_over_static":
            mse_dyn_shifted / mse_static,
        "max_matvec_err_vs_oracle": max_matvec_err,
        "certificate_bound_violations": bound_violations,
        "certificate_mse_mismatch": mse_mismatch,
        "negatives": {
            "gaussian_no_outliers": neg_gauss,
            "bits4_mse_ratio_vs_int8_minmax":
                mean([q.exact_mse for q in bits4]) / mse_int8,
            "bits4_stored_bytes_mean": mean([q.stored_bytes for q in bits4]),
            "misspecified_5pct_outliers_mse_ratio_vs_int8": neg_heavy_ratio,
            "tight_tolerance_0.05_rejection_rate": rejected / TOKENS,
        },
    }
    result["criteria"] = {
        "C1_decode_matvec_exact": max_matvec_err < 1e-9,
        "C2_mse_ratio_le_0.05": result["mse_ratio_vs_int8_minmax"] <= 0.05,
        "C3_bytes": stored <= 0.56 * fp16_bytes and stored <= 1.10 * int8_bytes,
        "C4_dynamic_vs_static_le_0.20":
            result["static_shifted_mse_ratio_dynamic_over_static"] <= 0.20,
        "C5_certificate": bound_violations == 0 and mse_mismatch < 1e-15,
    }
    result["all_criteria_pass"] = all(result["criteria"].values())
    with open("benchmark_dynamic_activation_quant.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
