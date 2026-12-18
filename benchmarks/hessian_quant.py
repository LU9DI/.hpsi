"""Synthetic, labeled evidence for the Hessian-aware quantization slice.

Invented Gaussian weights/activations only; downloaded_bytes=0; no
real model, no quality/latency claim. Held-out activations are drawn
from the same invented distribution as calibration for the positive
cases, and from a *shifted* distribution for the honest negatives.
Encode wall-clock is reported only to show this Python reference is
not a kernel.
"""
import json
import math
import random
import time

from hpsi.hessian_quant import HessianQuantizer


def make_weights(rng, rows, cols):
    return [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(rows)]


def make_activations(rng, samples, cols, rho, channel_scales):
    """x_j = s_j * (sqrt(rho)*z0 + sqrt(1-rho)*z_j): correlated channels."""
    out = []
    for _ in range(samples):
        z0 = rng.gauss(0, 1)
        out.append([channel_scales[j] * (math.sqrt(rho) * z0
                                         + math.sqrt(1 - rho) * rng.gauss(0, 1))
                    for j in range(cols)])
    return out


def output_mse(w, entry, quantizer, activations):
    total, count = 0.0, 0
    for x in activations:
        exact = [sum(w[r][c] * x[c] for c in range(entry.cols))
                 for r in range(entry.rows)]
        got = quantizer.matvec(entry, x)
        total += sum((a - b) ** 2 for a, b in zip(exact, got))
        count += entry.rows
    return total / count


def case(name, rows, cols, bits, rho, calib_samples, seed,
         heldout_rho=None, heldout_scales=None):
    rng = random.Random(seed)
    w = make_weights(rng, rows, cols)
    scales = [math.exp(rng.gauss(0, 0.7)) for _ in range(cols)]
    calib = make_activations(rng, calib_samples, cols, rho, scales)
    held = make_activations(rng, 256, cols,
                            rho if heldout_rho is None else heldout_rho,
                            scales if heldout_scales is None else heldout_scales)
    q = HessianQuantizer(enabled=True, bits=bits, group_size=64)
    t0 = time.perf_counter()
    gptq = q.encode(w, activations=calib)
    encode_s = time.perf_counter() - t0
    rtn = q.encode_rtn(w)
    h = HessianQuantizer.hessian_from_activations(calib, cols)
    obj_g = q.calibration_objective(gptq, w, h)
    obj_r = q.calibration_objective(rtn, w, h)
    mse_g = output_mse(w, gptq, q, held)
    mse_r = output_mse(w, rtn, q, held)
    return {
        "case": name, "rows": rows, "cols": cols, "bits": bits,
        "calibration_rho": rho, "calibration_samples": calib_samples,
        "heldout_rho": rho if heldout_rho is None else heldout_rho,
        "calibration_objective_ratio_gptq_over_rtn": obj_g / obj_r,
        "heldout_output_mse_ratio_gptq_over_rtn": mse_g / mse_r,
        "heldout_output_mse_gptq": mse_g, "heldout_output_mse_rtn": mse_r,
        "bytes": q.byte_plan(rows, cols),
        "python_reference_encode_seconds_not_a_latency_claim": round(encode_s, 4),
    }


def main():
    results = [
        case("A_int4_correlated", 64, 128, 4, 0.7, 512, seed=43),
        case("B_int3_correlated", 64, 128, 3, 0.7, 512, seed=44),
        case("C_int2_correlated", 64, 128, 2, 0.7, 512, seed=45),
        # Negatives: no correlation to exploit; distribution shift;
        # calibration far smaller than cols (rank-deficient Hessian).
        case("D_negative_uncorrelated", 64, 128, 4, 0.0, 512, seed=46),
        case("E_negative_shifted_heldout", 64, 128, 4, 0.9, 512, seed=47,
             heldout_rho=0.0,
             heldout_scales=[math.exp(random.Random(99 + j).gauss(0, 1.2))
                             for j in range(128)]),
        case("F_negative_tiny_calibration", 64, 128, 4, 0.7, 16, seed=48),
    ]
    geo = HessianQuantizer(enabled=True, bits=4, group_size=64).byte_plan(3584, 3584)
    verdict = all(
        r["heldout_output_mse_ratio_gptq_over_rtn"] < 1.0 for r in results[:3])
    print(json.dumps({
        "synthetic": True, "downloaded_bytes": 0,
        "dense_materialized": 0,
        "verdict_positive_cases_beat_rtn_heldout": verdict,
        "cases": results,
        "geometry_3584x3584_int4_byte_plan_only_not_encoded": geo,
    }, indent=2))


if __name__ == "__main__":
    main()
