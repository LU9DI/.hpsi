"""Synthetic, labelled evidence for the Tucker planner. Stdlib only.

Criteria are declared as constants BEFORE any measurement below.
downloaded_bytes=0: no model, no weights, no network.
"""
import json
import math
import random

from hpsi.tucker_factor import TuckerRefused, plan_tucker, slice_matvec, verify_certificate
from tests.test_tucker_factor import gaussian, planted

SEED = 20261218
# Pre-declared criteria
C1_PLANTED_EXACT_ERR_MAX = 1e-12
C2_PLANTED_RATIO_MAX = 0.35
C3_NOISE_SIGMA_001_TARGET = 0.1      # must be accepted at this target
C4_NOISE_SIGMA_001_ZERO_REFUSED = True
C5_GAUSSIAN_TARGET_01_REFUSED = True
C6_MATVEC_DIFF_MAX = 1e-9
C7_CERT_DIFF_MAX = 1e-12
C8_ALL_STORED_LT_DENSE = True


def scenario(name, tensor, target):
    try:
        plan = plan_tucker(tensor, target, enabled=True)
    except TuckerRefused as exc:
        return {"scenario": name, "target": target, "refused": True,
                "reason": str(exc)}
    return {"scenario": name, "target": target, "refused": False,
            "ranks": list(plan.ranks), "rel_error_exact": plan.rel_error,
            "stored_bytes": plan.stored_bytes, "dense_bytes": plan.dense_bytes,
            "storage_ratio": plan.stored_bytes / plan.dense_bytes}


def main():
    rng = random.Random(SEED)
    shape, ranks = (16, 16, 8), (6, 6, 4)
    tensor = planted(rng, shape, ranks)
    results = [scenario("planted 16x16x8 ranks(6,6,4)", tensor, 0.0)]
    for sigma, targets in ((0.01, (0.0, 0.02, 0.1)), (0.05, (0.02, 0.1, 0.3))):
        noisy = [[[v + rng.gauss(0, sigma) for v in row] for row in plane]
                 for plane in tensor]
        for t in targets:
            results.append(scenario(f"planted+noise sigma={sigma}", noisy, t))
    g = gaussian(rng, shape)
    for t in (0.0, 0.1, 0.5, 0.9):
        results.append(scenario("gaussian 16x16x8 (negative)", g, t))

    plan = plan_tucker(tensor, 0.0, enabled=True)
    x = [rng.gauss(0, 1) for _ in range(16)]
    matvec_diff = 0.0
    for k in range(8):
        got = slice_matvec(plan, k, x, enabled=True)
        want = [sum(tensor[i][j][k] * x[j] for j in range(16)) for i in range(16)]
        matvec_diff = max(matvec_diff, max(abs(a - b) for a, b in zip(got, want)))
    cert_diff = abs(verify_certificate(tensor, plan, enabled=True) - plan.rel_error)

    planted_row = results[0]
    checks = {
        "C1_planted_exact": planted_row["rel_error_exact"] <= C1_PLANTED_EXACT_ERR_MAX,
        "C2_planted_ratio": planted_row["storage_ratio"] <= C2_PLANTED_RATIO_MAX,
        "C3_noise001_accepted_at_0.1": any(
            r["scenario"].endswith("sigma=0.01") and r["target"] == C3_NOISE_SIGMA_001_TARGET
            and not r["refused"] for r in results),
        "C4_noise001_zero_refused": any(
            r["scenario"].endswith("sigma=0.01") and r["target"] == 0.0
            and r["refused"] for r in results) == C4_NOISE_SIGMA_001_ZERO_REFUSED,
        "C5_gaussian_0.1_refused": any(
            r["scenario"].startswith("gaussian") and r["target"] == 0.1
            and r["refused"] for r in results) == C5_GAUSSIAN_TARGET_01_REFUSED,
        "C6_matvec_diff": matvec_diff <= C6_MATVEC_DIFF_MAX,
        "C7_cert_diff": cert_diff <= C7_CERT_DIFF_MAX,
        "C8_stored_lt_dense": all(
            r["stored_bytes"] < r["dense_bytes"] for r in results if not r["refused"]
        ) == C8_ALL_STORED_LT_DENSE,
    }
    out = {"seed": SEED, "downloaded_bytes": 0, "synthetic": True,
           "shape": list(shape), "planted_ranks": list(ranks),
           "results": results, "matvec_max_diff": matvec_diff,
           "certificate_diff": cert_diff, "criteria": checks,
           "all_criteria_pass": all(checks.values())}
    with open("benchmark_tucker_factor.json", "w") as fh:
        json.dump(out, fh, indent=2)
    for r in results:
        if r["refused"]:
            print(f"{r['scenario']:36s} target={r['target']:<5} REFUSED")
        else:
            print(f"{r['scenario']:36s} target={r['target']:<5} ranks={tuple(r['ranks'])} "
                  f"err={r['rel_error_exact']:.3g} ratio={r['storage_ratio']:.4f} "
                  f"({r['stored_bytes']}/{r['dense_bytes']} B)")
    print(f"matvec_max_diff={matvec_diff:.3g} certificate_diff={cert_diff:.3g}")
    print("criteria:", checks)
    assert out["all_criteria_pass"], "pre-declared criteria failed"


if __name__ == "__main__":
    main()
