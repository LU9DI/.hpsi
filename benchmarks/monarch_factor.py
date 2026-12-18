"""Synthetic benchmark for the Monarch factorization planner.

Labelled synthetic evidence only: planted Monarch matrices and
Gaussian matrices, fixed seed, fp16 storage accounting,
downloaded_bytes=0.  Criteria C1-C8 are declared here, before any
measurement, as constants; the script exits non-zero if any fails.
No latency, quality, PPL or real-model claim is made.
"""

import json
import random
import sys

from hpsi.monarch_factor import monarch_matvec, plan_monarch, verify_certificate

SEED = 20261218
# Pre-declared criteria.
C1_PLANTED_64_EXACT = 1e-12       # rel. error ceiling, target 0
C2_PLANTED_64_GEOMETRY = (8, 8, 8, 8)
C3_PLANTED_64_MAX_RATIO = 0.26    # storage / dense
C4_NOISE_001_MAX_ERROR = 0.02     # accepted at declared target 0.02
C5_NOISE_005_REFUSED_AT = 0.02    # refused at this target
C6_GAUSSIAN_REFUSED_AT = (0.0, 0.1)
C7_GAUSSIAN_ACCEPTED_AT = 0.8     # only with large declared error
C8_MATVEC_MAX_DIFF = 1e-9
CRITERIA = {
    "C1_planted64_rel_error<=": C1_PLANTED_64_EXACT,
    "C2_planted64_geometry": C2_PLANTED_64_GEOMETRY,
    "C3_planted64_storage_ratio<=": C3_PLANTED_64_MAX_RATIO,
    "C4_noise_sigma0.01_error_at_target0.02<=": C4_NOISE_001_MAX_ERROR,
    "C5_noise_sigma0.05_refused_at_target": C5_NOISE_005_REFUSED_AT,
    "C6_gaussian64_refused_at_targets": C6_GAUSSIAN_REFUSED_AT,
    "C7_gaussian64_accepted_at_target": C7_GAUSSIAN_ACCEPTED_AT,
    "C8_matvec_max_diff<=": C8_MATVEC_MAX_DIFF,
}


def planted(rng, p, q, s, t):
    left = [[[rng.gauss(0, 1) for _ in range(s)] for _ in range(p)]
            for _ in range(q)]
    right = [[[rng.gauss(0, 1) for _ in range(t)] for _ in range(q)]
             for _ in range(s)]
    w = [[0.0] * (s * t) for _ in range(p * q)]
    for r1 in range(p):
        for r2 in range(q):
            for j1 in range(s):
                for j2 in range(t):
                    w[r1 * q + r2][j1 * t + j2] = left[r2][r1][j1] * right[j1][r2][j2]
    return w


def attempt(w, target):
    try:
        plan = plan_monarch(w, target, enabled=True)
    except ValueError as exc:
        return {"target": target, "accepted": False, "refusal": str(exc)}
    return {
        "target": target,
        "accepted": True,
        "geometry_pqst": [plan.p, plan.q, plan.s, plan.t],
        "rel_error_exact": plan.rel_error,
        "stored_values": plan.stored_values,
        "storage_bytes": plan.storage_bytes,
        "dense_bytes": plan.dense_bytes,
        "storage_ratio": plan.storage_bytes / plan.dense_bytes,
    }


def main():
    rng = random.Random(SEED)
    results = {}

    w64 = planted(rng, 8, 8, 8, 8)
    results["planted_monarch_64x64"] = attempt(w64, 0.0)
    plan = plan_monarch(w64, 0.0, enabled=True)
    x = [rng.gauss(0, 1) for _ in range(64)]
    y = monarch_matvec(plan, x, enabled=True)
    yd = [sum(w64[i][j] * x[j] for j in range(64)) for i in range(64)]
    results["matvec_max_diff_vs_planted_dense"] = max(
        abs(a - b) for a, b in zip(y, yd))
    results["certificate_diff"] = abs(
        verify_certificate(plan, w64, enabled=True) - plan.rel_error)

    w_rect = planted(rng, 4, 8, 8, 8)  # 32x64
    results["planted_monarch_32x64"] = attempt(w_rect, 0.0)

    for sigma in (0.01, 0.05):
        noisy = [[v + rng.gauss(0, sigma) for v in row] for row in w64]
        results["planted64_plus_noise_sigma_%s" % sigma] = [
            attempt(noisy, t) for t in (0.0, 0.02, 0.10)]

    gauss = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
    results["gaussian_64x64_negative"] = [
        attempt(gauss, t) for t in (0.0, 0.1, 0.5, 0.8)]

    # Declared geometry arithmetic (not a measurement): IF a
    # 4096x4096 fp16 matrix were Monarch with p=q=s=t=64, storage
    # would be 2*64**3 values.  Untested on any real weight.
    results["declared_geometry_arithmetic_4096"] = {
        "dense_bytes_fp16": 4096 * 4096 * 2,
        "monarch_bytes_fp16_incl_header": 16 + 2 * 64 ** 3 * 2,
        "ratio": (16 + 2 * 64 ** 3 * 2) / (4096 * 4096 * 2),
    }

    checks = {
        "C1": results["planted_monarch_64x64"]["rel_error_exact"]
              <= C1_PLANTED_64_EXACT,
        "C2": tuple(results["planted_monarch_64x64"]["geometry_pqst"])
              == C2_PLANTED_64_GEOMETRY,
        "C3": results["planted_monarch_64x64"]["storage_ratio"]
              <= C3_PLANTED_64_MAX_RATIO,
        "C4": results["planted64_plus_noise_sigma_0.01"][1]["accepted"]
              and results["planted64_plus_noise_sigma_0.01"][1]["rel_error_exact"]
              <= C4_NOISE_001_MAX_ERROR,
        "C5": not results["planted64_plus_noise_sigma_0.05"][1]["accepted"],
        "C6": not results["gaussian_64x64_negative"][0]["accepted"]
              and not results["gaussian_64x64_negative"][1]["accepted"],
        "C7": results["gaussian_64x64_negative"][3]["accepted"],
        "C8": results["matvec_max_diff_vs_planted_dense"] <= C8_MATVEC_MAX_DIFF,
    }
    report = {
        "evidence": "synthetic, labelled; planted Monarch + Gaussian, "
                    "seed %d, fp16 accounting" % SEED,
        "downloaded_bytes": 0,
        "criteria_predeclared": {k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in CRITERIA.items()},
        "checks": checks,
        "all_criteria_pass": all(checks.values()),
        "results": results,
    }
    with open("benchmark_monarch_factor.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["all_criteria_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
