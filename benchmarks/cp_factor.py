"""Synthetic benchmark for hpsi_cp_factor. Criteria declared BEFORE measuring.

All tensors are synthetic (planted CP / planted+noise / Gaussian), seed
fixed, fp16 accounting, downloaded_bytes=0.  Nothing here measures a real
model, quality, PPL, or latency.
"""

import json
import random

from hpsi.cp_factor import CpRefused, plan_cp, slice_matvec, verify_certificate

SEED = 20261218
SHAPE = (12, 12, 6)
PLANTED_RANK = 4

# Pre-declared criteria (constants, written before any measurement):
CRITERIA = {
    "C1_planted_exact_rank_le_planted_err_lt_1e-9": True,
    "C2_noise001_target0_refused": True,
    "C3_noise001_target002_accepted_err_le_target": True,
    "C4_gaussian_target010_refused": True,
    "C5_gaussian_target090_accepted_certificate_exact": True,
    "C6_slice_matvec_vs_dense_max_diff_lt_1e-8": True,
    "C7_certificate_recompute_diff_lt_1e-12": True,
    "C8_planted_storage_ratio_lt_0.25": True,
}


def planted(noise=0.0, seed=SEED):
    rng = random.Random(seed)
    d1, d2, d3 = SHAPE
    a = [[rng.gauss(0, 1) for _ in range(PLANTED_RANK)] for _ in range(d1)]
    b = [[rng.gauss(0, 1) for _ in range(PLANTED_RANK)] for _ in range(d2)]
    c = [[rng.gauss(0, 1) for _ in range(PLANTED_RANK)] for _ in range(d3)]
    return [[[sum(a[i][r] * b[j][r] * c[k][r] for r in range(PLANTED_RANK))
              + (rng.gauss(0, noise) if noise else 0.0)
              for k in range(d3)] for j in range(d2)] for i in range(d1)]


def gaussian(seed=SEED + 1):
    rng = random.Random(seed)
    d1, d2, d3 = SHAPE
    return [[[rng.gauss(0, 1) for _ in range(d3)]
             for _ in range(d2)] for _ in range(d1)]


def scenario(name, tensor, target):
    try:
        plan = plan_cp(tensor, target, enabled=True)
    except CpRefused as exc:
        return {"scenario": name, "target": target, "result": "refused",
                "detail": str(exc)}
    return {"scenario": name, "target": target, "result": "accepted",
            "rank": plan.rank, "rel_error_exact": plan.rel_error,
            "stored_bytes": plan.stored_bytes, "dense_bytes": plan.dense_bytes,
            "storage_ratio": plan.stored_bytes / plan.dense_bytes,
            "als_sweeps": plan.sweeps}


def main():
    results = []
    t_planted = planted()
    results.append(scenario("planted_rank4", t_planted, 0.0))
    t_n1 = planted(noise=0.01)
    results.append(scenario("planted+noise0.01", t_n1, 0.0))
    results.append(scenario("planted+noise0.01", t_n1, 0.02))
    results.append(scenario("planted+noise0.01", t_n1, 0.10))
    t_n5 = planted(noise=0.05)
    results.append(scenario("planted+noise0.05", t_n5, 0.02))
    results.append(scenario("planted+noise0.05", t_n5, 0.10))
    t_gauss = gaussian()
    results.append(scenario("gaussian_negative", t_gauss, 0.10))
    results.append(scenario("gaussian_negative", t_gauss, 0.50))
    results.append(scenario("gaussian_negative", t_gauss, 0.90))

    plan = plan_cp(t_planted, 0.0, enabled=True)
    rng = random.Random(7)
    x = [rng.gauss(0, 1) for _ in range(SHAPE[1])]
    matvec_diff = max(
        abs(g - sum(t_planted[i][j][k] * x[j] for j in range(SHAPE[1])))
        for k in range(SHAPE[2])
        for i, g in enumerate(slice_matvec(plan, k, x, enabled=True)))
    cert_diff = abs(verify_certificate(t_planted, plan, enabled=True)
                    - plan.rel_error)

    by = {(r["scenario"], r["target"]): r for r in results}
    checks = {
        "C1_planted_exact_rank_le_planted_err_lt_1e-9":
            by[("planted_rank4", 0.0)]["result"] == "accepted"
            and by[("planted_rank4", 0.0)]["rank"] <= PLANTED_RANK
            and by[("planted_rank4", 0.0)]["rel_error_exact"] < 1e-9,
        "C2_noise001_target0_refused":
            by[("planted+noise0.01", 0.0)]["result"] == "refused",
        "C3_noise001_target002_accepted_err_le_target":
            by[("planted+noise0.01", 0.02)]["result"] == "accepted"
            and by[("planted+noise0.01", 0.02)]["rel_error_exact"] <= 0.02,
        "C4_gaussian_target010_refused":
            by[("gaussian_negative", 0.10)]["result"] == "refused",
        "C5_gaussian_target090_accepted_certificate_exact":
            by[("gaussian_negative", 0.90)]["result"] == "accepted"
            and by[("gaussian_negative", 0.90)]["rel_error_exact"] <= 0.90,
        "C6_slice_matvec_vs_dense_max_diff_lt_1e-8": matvec_diff < 1e-8,
        "C7_certificate_recompute_diff_lt_1e-12": cert_diff < 1e-12,
        "C8_planted_storage_ratio_lt_0.25":
            by[("planted_rank4", 0.0)]["storage_ratio"] < 0.25,
    }
    # Declared geometry arithmetic (NOT a measurement): IF a stack of 8
    # matrices 4096x4096 fp16 were CP rank 512, storage would be
    # 16 + 512*(4096+4096+8)*2 bytes vs dense 8*4096*4096*2.
    hyp_stored = 16 + 512 * (4096 + 4096 + 8) * 2
    hyp_dense = 8 * 4096 * 4096 * 2
    report = {
        "synthetic_only": True,
        "downloaded_bytes": 0,
        "seed": SEED,
        "shape": SHAPE,
        "planted_rank": PLANTED_RANK,
        "criteria_predeclared": CRITERIA,
        "criteria_pass": checks,
        "all_criteria_pass": all(checks.values()),
        "scenarios": results,
        "slice_matvec_max_diff_vs_dense": matvec_diff,
        "certificate_recompute_diff": cert_diff,
        "geometry_hypothesis_not_measured": {
            "stack": "8 x 4096x4096 fp16, hypothetical CP rank 512",
            "stored_bytes": hyp_stored,
            "dense_bytes": hyp_dense,
            "ratio": hyp_stored / hyp_dense,
        },
    }
    with open("benchmark_cp_factor.json", "w") as fh:
        json.dump(report, fh, indent=2)
    for r in results:
        print(r)
    print("matvec_diff", matvec_diff, "cert_diff", cert_diff)
    print("all_criteria_pass", report["all_criteria_pass"])
    if not report["all_criteria_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
