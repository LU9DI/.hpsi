"""Synthetic benchmark for the tensor-train planner. Criteria C1-C8 are
declared below BEFORE any measurement. All matrices are synthetic and
labelled as such; no model, no download (downloaded_bytes=0), no claim
about real weights, quality, PPL or latency.
"""

import json
import math
import random

from hpsi.tensor_train import (
    TensorTrainPlan,
    plan_tensor_train,
    reconstruct,
    tensor_train_matvec,
    verify_certificate,
)

RF = (4, 4, 4)
CF = (4, 4, 4)  # 64x64, fp16 accounting
SEED = 20261218

# --- Pre-declared criteria (before measuring) ---
C1_PLANTED_R2_EXACT_ERR_LT = 1e-9
C2_PLANTED_R2_STORAGE_RATIO_LT = 0.05
C3_IDENTITY_RANKS = (1, 1)
C4_NOISE_001_TARGET_005_MET = True
C5_NOISE_ZERO_TARGET_REFUSED = True
C6_RANDOM_TARGETS_REFUSED = (0.0, 0.01, 0.10)
C7_MATVEC_MAX_DIFF_LT = 1e-8
C8_CERTIFICATE_MATCH_LT = 1e-12


def planted(ranks, seed=SEED):
    rng = random.Random(seed)
    bonds = (1,) + tuple(ranks) + (1,)
    cores = tuple(
        tuple(rng.gauss(0, 1) for _ in range(bonds[t] * RF[t] * CF[t] * bonds[t + 1]))
        for t in range(3))
    plan = TensorTrainPlan(RF, CF, tuple(ranks), cores, 64, 64, 0.0, 0.0, 0, 0, 2)
    return reconstruct(plan, enabled=True)


def attempt(w, target, max_rank=16):
    try:
        p = plan_tensor_train(w, RF, CF, target_rel_error=target,
                              max_rank=max_rank, enabled=True)
        return {"target": target, "refused": False, "ranks": list(p.ranks),
                "rel_error": p.rel_error, "storage_bytes": p.storage_bytes,
                "dense_bytes": p.dense_bytes,
                "storage_ratio": p.storage_bytes / p.dense_bytes}
    except ValueError as e:
        return {"target": target, "refused": True, "reason": str(e)}


def main():
    results = {"synthetic": True, "downloaded_bytes": 0, "seed": SEED,
               "shape": "64x64", "row_factors": list(RF), "col_factors": list(CF),
               "bytes_per_value": 2, "scenarios": {}}

    w2 = planted((2, 2))
    results["scenarios"]["planted_rank2"] = attempt(w2, 0.0)
    results["scenarios"]["planted_rank3"] = attempt(planted((3, 3)), 0.0)
    ident = [[1.0 if i == j else 0.0 for j in range(64)] for i in range(64)]
    results["scenarios"]["identity"] = attempt(ident, 0.0)

    for sigma, targets in ((0.01, (0.0, 0.01, 0.05)), (0.05, (0.01, 0.05, 0.10))):
        rng = random.Random(SEED + 1)
        w = [[v + rng.gauss(0, sigma) for v in row] for row in w2]
        results["scenarios"][f"rank2_plus_noise_{sigma}"] = [attempt(w, t) for t in targets]

    rng = random.Random(42)
    wr = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
    results["scenarios"]["gaussian_random_negative"] = [
        attempt(wr, t) for t in (0.0, 0.01, 0.10, 0.50, 0.90)]

    plan = plan_tensor_train(w2, RF, CF, target_rel_error=0.0, enabled=True)
    rng = random.Random(3)
    x = [rng.gauss(0, 1) for _ in range(64)]
    y = tensor_train_matvec(plan, x, enabled=True)
    yd = [sum(a * b for a, b in zip(row, x)) for row in w2]
    results["matvec_max_diff"] = max(abs(a - b) for a, b in zip(y, yd))
    results["certificate_match"] = abs(
        verify_certificate(plan, w2, enabled=True) - plan.rel_error)

    # Declared geometry arithmetic only (NOT a measurement): IF a
    # 4096x4096 fp16 matrix factorized as (16,16,16)x(16,16,16) had
    # bond ranks (4,4): params = 256*4 + 4*256*4 + 4*256 = 6144.
    results["geometry_arithmetic_only"] = {
        "dense_bytes_4096x4096_fp16": 4096 * 4096 * 2,
        "tt_bytes_if_ranks_4_4": 6144 * 2 + 16 + 8 * 3,
        "ratio": (6144 * 2 + 40) / (4096 * 4096 * 2),
        "note": "hypothesis arithmetic, not tested on any real weight",
    }

    s = results["scenarios"]
    noise001 = {a["target"]: a for a in s["rank2_plus_noise_0.01"]}
    rand = {a["target"]: a for a in s["gaussian_random_negative"]}
    criteria = {
        "C1_planted_r2_exact": s["planted_rank2"]["rel_error"] < C1_PLANTED_R2_EXACT_ERR_LT,
        "C2_planted_r2_ratio": s["planted_rank2"]["storage_ratio"] < C2_PLANTED_R2_STORAGE_RATIO_LT,
        "C3_identity_rank1": tuple(s["identity"]["ranks"]) == C3_IDENTITY_RANKS,
        "C4_noise001_target005_met": not noise001[0.05]["refused"]
            and noise001[0.05]["rel_error"] <= 0.05,
        "C5_noise_zero_refused": noise001[0.0]["refused"] == C5_NOISE_ZERO_TARGET_REFUSED,
        "C6_random_refused": all(rand[t]["refused"] for t in C6_RANDOM_TARGETS_REFUSED),
        "C7_matvec": results["matvec_max_diff"] < C7_MATVEC_MAX_DIFF_LT,
        "C8_certificate": results["certificate_match"] < C8_CERTIFICATE_MATCH_LT,
    }
    results["criteria"] = criteria
    results["all_criteria_green"] = all(criteria.values())
    with open("benchmark_tensor_train.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
