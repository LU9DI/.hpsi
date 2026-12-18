"""Synthetic benchmark for sigma-delta quantization (labeled synthetic).

No model, no download: downloaded_bytes=0.  Criteria are declared here,
before any measurement runs, and the script exits nonzero if any fails.

Pre-declared criteria (int4, 64 rows x 1024, RMS-1 activations):
  C1 DC:      alpha=1 output MSE <= RTN / 50
  C2 smooth:  alpha=1 output MSE <= RTN / 10
  C3 iid:     alpha=1 output MSE >= RTN * 1.5   (negative, expected)
  C4 alt:     alpha=1 output MSE >= RTN * 2     (negative, expected)
  C5 selector (calibration/eval disjoint): smooth picks alpha>=0.75 and
     eval MSE <= RTN/10; iid and alt pick alpha=0 (exact RTN fallback)
  C6 certificate: alpha=1 max prefix error <= 0.5 LSB, saturated == 0
  C7 pointwise weight MSE alpha=1 > RTN (negative, expected)
"""

import json
import math
import random
import sys

from hpsi.sigma_delta_quant import quantize_matrix, select_alpha

CRITERIA = {
    "C1_dc_ratio_max": 1 / 50,
    "C2_smooth_ratio_max": 1 / 10,
    "C3_iid_ratio_min": 1.5,
    "C4_alt_ratio_min": 2.0,
    "C5_selector_smooth_eval_ratio_max": 1 / 10,
    "C6_prefix_lsb_max": 0.5,
}
ROWS, WIDTH, BITS = 64, 1024, 4


def make_rows(seed):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(WIDTH)] for _ in range(ROWS)]


def make_acts(kind, seed, n):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if kind == "dc":
            v = [1.0] * WIDTH
        elif kind == "smooth":
            ph = rng.uniform(0, 6.28)
            v = [math.sin(2 * math.pi * i / 64 + ph)
                 + 0.5 * math.sin(2 * math.pi * i / 23 + ph)
                 for i in range(WIDTH)]
        elif kind == "alt":
            v = [1.0 if i % 2 == 0 else -1.0 for i in range(WIDTH)]
        else:  # iid
            v = [rng.gauss(0, 1) for _ in range(WIDTH)]
        rms = math.sqrt(sum(x * x for x in v) / WIDTH)
        out.append([x / rms for x in v])
    return out


def out_mse(rows, acts, alpha, bits=BITS):
    qrows = quantize_matrix(rows, bits=bits, alpha=alpha, enabled=True)
    total, count = 0.0, 0
    for row, q in zip(rows, qrows):
        dq = [c * q.scale for c in q.codes]
        for act in acts:
            err = sum((d - w) * x for d, w, x in zip(dq, row, act))
            total += err * err
            count += 1
    return total / count


def main():
    rows = make_rows(seed=62)
    result = {"synthetic": True, "downloaded_bytes": 0, "rows": ROWS,
              "width": WIDTH, "bits": BITS, "criteria": CRITERIA, "cases": {}}
    ok = True
    for kind in ("dc", "smooth", "iid", "alt"):
        eval_acts = make_acts(kind, seed=1000, n=32)
        entry = {}
        for alpha in (0.0, 0.5, 1.0):
            entry[f"alpha_{alpha}"] = out_mse(rows, eval_acts, alpha)
        entry["ratio_alpha1_vs_rtn"] = entry["alpha_1.0"] / entry["alpha_0.0"]
        entry["ratio_alpha05_vs_rtn"] = entry["alpha_0.5"] / entry["alpha_0.0"]
        # selector: calibration seed disjoint from eval seed
        sel = select_alpha(rows, make_acts(kind, seed=2000, n=16),
                           bits=BITS, enabled=True)
        entry["selector_alpha"] = sel.alpha
        entry["selector_eval_ratio_vs_rtn"] = (
            out_mse(rows, eval_acts, sel.alpha) / entry["alpha_0.0"])
        result["cases"][kind] = entry
    q1 = quantize_matrix(rows, bits=BITS, alpha=1.0, enabled=True)
    q0 = quantize_matrix(rows, bits=BITS, alpha=0.0, enabled=True)
    result["max_prefix_error_lsb_alpha1"] = max(
        q.max_prefix_error_lsb for q in q1)
    result["saturated_alpha1"] = sum(q.saturated for q in q1)
    result["weight_mse_rtn"] = sum(q.weight_mse for q in q0) / ROWS
    result["weight_mse_alpha1"] = sum(q.weight_mse for q in q1) / ROWS
    result["weight_mse_ratio"] = (result["weight_mse_alpha1"]
                                  / result["weight_mse_rtn"])
    # int8 spot check, DC only
    dc = make_acts("dc", seed=1000, n=32)
    result["int8_dc_ratio_alpha1_vs_rtn"] = (
        out_mse(rows, dc, 1.0, bits=8) / out_mse(rows, dc, 0.0, bits=8))

    c = result["cases"]
    checks = {
        "C1": c["dc"]["ratio_alpha1_vs_rtn"] <= CRITERIA["C1_dc_ratio_max"],
        "C2": c["smooth"]["ratio_alpha1_vs_rtn"]
              <= CRITERIA["C2_smooth_ratio_max"],
        "C3": c["iid"]["ratio_alpha1_vs_rtn"] >= CRITERIA["C3_iid_ratio_min"],
        "C4": c["alt"]["ratio_alpha1_vs_rtn"] >= CRITERIA["C4_alt_ratio_min"],
        "C5_smooth": c["smooth"]["selector_alpha"] >= 0.75 and
                     c["smooth"]["selector_eval_ratio_vs_rtn"]
                     <= CRITERIA["C5_selector_smooth_eval_ratio_max"],
        "C5_iid": c["iid"]["selector_alpha"] == 0.0,
        "C5_alt": c["alt"]["selector_alpha"] == 0.0,
        "C6": result["max_prefix_error_lsb_alpha1"]
              <= CRITERIA["C6_prefix_lsb_max"] + 1e-9
              and result["saturated_alpha1"] == 0,
        "C7": result["weight_mse_ratio"] > 1.0,
    }
    result["checks"] = checks
    ok = all(checks.values())
    result["all_criteria_pass"] = ok
    print(json.dumps(result, indent=2))
    with open("benchmark_sigma_delta_quant.json", "w") as fh:
        json.dump(result, fh, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
