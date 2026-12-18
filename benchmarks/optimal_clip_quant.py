"""Synthetic benchmark for MSE-optimal per-group clipping.

All data is invented in-process (seeded); downloaded_bytes=0, no real
weights, no quality/perplexity/latency claim. Baseline is plain
minmax RTN in the *identical* stored format (``alpha_min=1.0``), so
byte counts are directly comparable.

Criteria fixed in this file:
  C1  decode/matvec consistency exact in every case;
  C2  Gaussian bits4 group64: clip MSE <= 0.90x minmax MSE;
  C3  Gaussian bits3 group64: clip MSE <= 0.75x minmax MSE;
  C4  Gaussian bits4: group128+clip MSE <= group64+minmax MSE with
      strictly fewer encoded bytes (clipping buys a larger group);
  C5  same-shape clip bytes == minmax bytes, and in-sample MSE
      ratio <= 1.0 in every case (alpha=1.0 is always a candidate).

Negatives are measured and reported regardless of the verdict:
bits8 gain, uniform-distribution gain, worst single-weight error
growth, calibration-weighted clipping under activation shift, and
encode-time search evaluations.
"""

from __future__ import annotations

import json
import math
import random
import time

from hpsi.optimal_clip_quant import decode_matrix, encode_matrix, matvec

ROWS, COLS = 64, 512


def make_matrix(kind: str, seed: int):
    rng = random.Random(seed)
    out = []
    for _ in range(ROWS):
        row = []
        for _ in range(COLS):
            if kind == "gauss":
                v = rng.gauss(0.0, 0.02)
            elif kind == "laplace":
                v = rng.expovariate(1.0 / 0.02)
                if rng.random() < 0.5:
                    v = -v
            elif kind == "outlier":
                v = rng.gauss(0.0, 0.02)
                if rng.random() < 0.01:
                    v *= 10.0
            elif kind == "uniform":
                v = rng.uniform(-0.035, 0.035)
            else:  # pragma: no cover
                raise ValueError(kind)
            row.append(v)
        out.append(row)
    return out


def run_case(matrix, bits, group_size, column_weights=None):
    clip_blob, clip = encode_matrix(
        matrix, bits=bits, group_size=group_size,
        column_weights=column_weights, enabled=True)
    mm_blob, mm = encode_matrix(
        matrix, bits=bits, group_size=group_size, alpha_min=1.0,
        column_weights=column_weights, enabled=True)
    # C1: matvec over the blob equals fsum over the decoded matrix.
    rng = random.Random(99)
    x = [rng.gauss(0.0, 1.0) for _ in range(COLS)]
    decoded = decode_matrix(clip_blob, enabled=True)
    expected = [math.fsum(d * xv for d, xv in zip(row, x))
                for row in decoded]
    exact = matvec(clip_blob, x, enabled=True) == expected
    return {
        "bits": bits, "group_size": group_size,
        "clip_mse": clip["mse"], "minmax_mse": mm["mse"],
        "mse_ratio": clip["mse"] / mm["mse"] if mm["mse"] else 1.0,
        "mean_alpha": clip["mean_alpha"], "min_alpha": clip["min_alpha"],
        "clipped_count": clip["clipped_count"],
        "clip_bytes": len(clip_blob), "minmax_bytes": len(mm_blob),
        "bits_per_weight": clip["bits_per_weight"],
        "max_abs_error_clip": clip["max_abs_error"],
        "max_abs_error_minmax": mm["max_abs_error"],
        "max_abs_error_ratio": (clip["max_abs_error"] / mm["max_abs_error"]
                                if mm["max_abs_error"] else 1.0),
        "search_evaluations": clip["search_evaluations"],
        "matvec_exact": exact,
    }


def output_relmse(matrix, blob, xs):
    num = den = 0.0
    for x in xs:
        ref = [math.fsum(w * xv for w, xv in zip(row, x)) for row in matrix]
        got = matvec(blob, x, enabled=True)
        num += math.fsum((a - b) ** 2 for a, b in zip(ref, got))
        den += math.fsum(a * a for a in ref)
    return num / den


def main():
    started = time.perf_counter()
    cases = {}
    matrices = {kind: make_matrix(kind, seed=20261218 + i)
                for i, kind in enumerate(
                    ["gauss", "laplace", "outlier", "uniform"])}
    for kind, matrix in matrices.items():
        cases[f"{kind}_bits4_gs64"] = run_case(matrix, 4, 64)
    cases["gauss_bits3_gs64"] = run_case(matrices["gauss"], 3, 64)
    cases["gauss_bits8_gs64"] = run_case(matrices["gauss"], 8, 64)
    for gs in (32, 128, 256):
        cases[f"gauss_bits4_gs{gs}"] = run_case(matrices["gauss"], 4, gs)

    # Output error (not just weight MSE), Gaussian activations.
    rng = random.Random(4242)
    xs = [[rng.gauss(0.0, 1.0) for _ in range(COLS)] for _ in range(16)]
    clip_blob, _ = encode_matrix(matrices["gauss"], bits=4, enabled=True)
    mm_blob, _ = encode_matrix(matrices["gauss"], bits=4, alpha_min=1.0,
                               enabled=True)
    output = {
        "clip_relmse": output_relmse(matrices["gauss"], clip_blob, xs),
        "minmax_relmse": output_relmse(matrices["gauss"], mm_blob, xs),
    }
    output["ratio"] = output["clip_relmse"] / output["minmax_relmse"]

    # Calibration-weighted clipping under activation shift (adversarial
    # synthetic): even columns small weights, odd columns large.
    # Calibration says even columns dominate the output; evaluation
    # reverses that. Weighted clipping should win under calibration
    # and lose under shift -- both directions are reported.
    rng = random.Random(777)
    shift_matrix = [[rng.gauss(0.0, 0.05) if c % 2 == 0
                     else rng.gauss(0.0, 1.0) for c in range(COLS)]
                    for _ in range(ROWS)]
    calib_weights = [10000.0 if c % 2 == 0 else 1.0 for c in range(COLS)]
    w_blob, w_rep = encode_matrix(shift_matrix, bits=4,
                                  column_weights=calib_weights,
                                  enabled=True)
    p_blob, p_rep = encode_matrix(shift_matrix, bits=4, enabled=True)
    m_blob, _ = encode_matrix(shift_matrix, bits=4, alpha_min=1.0,
                              enabled=True)
    rng = random.Random(778)
    calib_xs = [[rng.gauss(0.0, 100.0) if c % 2 == 0
                 else rng.gauss(0.0, 1.0) for c in range(COLS)]
                for _ in range(8)]
    shift_xs = [[rng.gauss(0.0, 0.01) if c % 2 == 0
                 else rng.gauss(0.0, 1.0) for c in range(COLS)]
                for _ in range(8)]
    shift = {
        "weighted_mean_alpha": w_rep["mean_alpha"],
        "plain_mean_alpha": p_rep["mean_alpha"],
        "under_calibration": {
            "weighted_clip": output_relmse(shift_matrix, w_blob, calib_xs),
            "plain_clip": output_relmse(shift_matrix, p_blob, calib_xs),
            "minmax": output_relmse(shift_matrix, m_blob, calib_xs),
        },
        "under_shift": {
            "weighted_clip": output_relmse(shift_matrix, w_blob, shift_xs),
            "plain_clip": output_relmse(shift_matrix, p_blob, shift_xs),
            "minmax": output_relmse(shift_matrix, m_blob, shift_xs),
        },
    }

    criteria = {
        "C1_matvec_exact_all": all(c["matvec_exact"]
                                   for c in cases.values()),
        "C2_gauss_bits4_ratio_le_0.90":
            cases["gauss_bits4_gs64"]["mse_ratio"] <= 0.90,
        "C3_gauss_bits3_ratio_le_0.75":
            cases["gauss_bits3_gs64"]["mse_ratio"] <= 0.75,
        "C4_gs128_clip_beats_gs64_minmax_fewer_bytes": (
            cases["gauss_bits4_gs128"]["clip_mse"]
            <= cases["gauss_bits4_gs64"]["minmax_mse"]
            and cases["gauss_bits4_gs128"]["clip_bytes"]
            < cases["gauss_bits4_gs64"]["minmax_bytes"]),
        "C5_same_bytes_and_never_worse_in_sample": all(
            c["clip_bytes"] == c["minmax_bytes"] and c["mse_ratio"] <= 1.0
            for c in cases.values()),
    }
    result = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "shape": [ROWS, COLS],
        "criteria": criteria,
        "verdict": "PASS" if all(criteria.values()) else "FAIL",
        "cases": cases,
        "output_error_gauss_bits4": output,
        "calibration_shift": shift,
        "int3_clip_vs_int4_minmax_gauss": {
            "int3_clip_mse": cases["gauss_bits3_gs64"]["clip_mse"],
            "int3_clip_bytes": cases["gauss_bits3_gs64"]["clip_bytes"],
            "int4_minmax_mse": cases["gauss_bits4_gs64"]["minmax_mse"],
            "int4_minmax_bytes": cases["gauss_bits4_gs64"]["minmax_bytes"],
        },
        "elapsed_seconds_python_reference": time.perf_counter() - started,
    }
    with open("benchmark_optimal_clip_quant.json", "w",
              encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(json.dumps({"verdict": result["verdict"], "criteria": criteria,
                      "output_ratio": output["ratio"],
                      "shift": shift}, indent=2))
    for name, case in cases.items():
        print(f"{name}: mse_ratio={case['mse_ratio']:.4f} "
              f"mean_alpha={case['mean_alpha']:.3f} "
              f"clipped={case['clipped_count']} "
              f"bytes={case['clip_bytes']} "
              f"maxerr_ratio={case['max_abs_error_ratio']:.2f}")


if __name__ == "__main__":
    main()
