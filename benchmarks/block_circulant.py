"""Synthetic benchmark for block-circulant factorization (labelled synthetic).

Criteria C1-C8 are declared here BEFORE measurement. No model, no download
(downloaded_bytes=0), no quality/PPL/latency claim: planted/noisy/random
64x64 matrices, fp16 storage accounting, fixed seed.
"""

import json
import math
import random

from hpsi.block_circulant import (
    block_circulant_matvec,
    plan_block_circulant,
    reconstruct,
    verify_certificate,
)

SEED = 20261218
# Pre-declared criteria.
C1_PLANTED_B8_EXACT = "planted b=8, target 0: block_size==8, rel_error<1e-12, storage ratio<=0.15"
C2_IDENTITY_LARGEST = "identity, target 0: block_size==64, rel_error<1e-12"
C3_NOISE = "planted b=8 + sigma=0.01: target 0 refused, target 0.02 accepted at b=8"
C4_RANDOM_REFUSED = "gaussian random: targets 0/0.10/0.50 all refused"
C5_RANDOM_LOOSE = "gaussian random, target 0.80: only b=2, rel_error~=sqrt(1/2) +-0.03"
C6_MATVEC = "matvec vs dense reconstructed: max diff < 1e-9"
C7_CERTIFICATE = "certificate recomputed == reported (diff < 1e-12)"
C8_STORAGE = "storage accounting exact: 16 + (m*n/b)*bytes_per_value < dense"


def planted(rows, cols, b, rng):
    gens = [[tuple(rng.gauss(0, 1) for _ in range(b))
             for _ in range(cols // b)] for _ in range(rows // b)]
    w = [[0.0] * cols for _ in range(rows)]
    for bi in range(rows // b):
        for bj in range(cols // b):
            for i in range(b):
                for j in range(b):
                    w[bi * b + i][bj * b + j] = gens[bi][bj][(i - j) % b]
    return w


def attempt(w, target):
    try:
        p = plan_block_circulant(w, target_rel_error=target, enabled=True)
        return {"target": target, "accepted": True, "block_size": p.block_size,
                "rel_error": p.rel_error, "storage_bytes": p.storage_bytes,
                "dense_bytes": p.dense_bytes,
                "storage_ratio": p.storage_bytes / p.dense_bytes}
    except ValueError as e:
        return {"target": target, "accepted": False, "refusal": str(e)}


def main():
    rng = random.Random(SEED)
    results = {"seed": SEED, "downloaded_bytes": 0, "synthetic": True,
               "criteria": [C1_PLANTED_B8_EXACT, C2_IDENTITY_LARGEST, C3_NOISE,
                            C4_RANDOM_REFUSED, C5_RANDOM_LOOSE, C6_MATVEC,
                            C7_CERTIFICATE, C8_STORAGE],
               "scenarios": {}}

    w8 = planted(64, 64, 8, rng)
    results["scenarios"]["planted_b8"] = [attempt(w8, 0.0)]
    w16 = planted(64, 64, 16, rng)
    results["scenarios"]["planted_b16"] = [attempt(w16, 0.0)]
    ident = [[1.0 if i == j else 0.0 for j in range(64)] for i in range(64)]
    results["scenarios"]["identity"] = [attempt(ident, 0.0)]

    noisy001 = [[v + rng.gauss(0, 0.01) for v in row] for row in w8]
    results["scenarios"]["planted_b8_noise_0.01"] = [
        attempt(noisy001, 0.0), attempt(noisy001, 0.02)]
    noisy005 = [[v + rng.gauss(0, 0.05) for v in row] for row in w8]
    results["scenarios"]["planted_b8_noise_0.05"] = [
        attempt(noisy005, 0.02), attempt(noisy005, 0.10)]

    rand = [[rng.gauss(0, 1) for _ in range(64)] for _ in range(64)]
    results["scenarios"]["gaussian_random_negative"] = [
        attempt(rand, t) for t in (0.0, 0.10, 0.50, 0.80)]

    plan = plan_block_circulant(w8, target_rel_error=0.0, enabled=True)
    x = [rng.gauss(0, 1) for _ in range(64)]
    y = block_circulant_matvec(plan, x, enabled=True)
    rec = reconstruct(plan, enabled=True)
    y_ref = [sum(rec[i][j] * x[j] for j in range(64)) for i in range(64)]
    results["matvec_max_diff"] = max(abs(a - b) for a, b in zip(y, y_ref))
    results["certificate_diff"] = abs(
        verify_certificate(plan, w8, enabled=True) - plan.rel_error)

    s = results["scenarios"]
    checks = {
        "C1": (s["planted_b8"][0]["accepted"]
               and s["planted_b8"][0]["block_size"] == 8
               and s["planted_b8"][0]["rel_error"] < 1e-12
               and s["planted_b8"][0]["storage_ratio"] <= 0.15),
        "C2": (s["identity"][0]["accepted"]
               and s["identity"][0]["block_size"] == 64
               and s["identity"][0]["rel_error"] < 1e-12),
        "C3": (not s["planted_b8_noise_0.01"][0]["accepted"]
               and s["planted_b8_noise_0.01"][1]["accepted"]
               and s["planted_b8_noise_0.01"][1]["block_size"] == 8),
        "C4": all(not a["accepted"] for a in s["gaussian_random_negative"][:3]),
        "C5": (s["gaussian_random_negative"][3]["accepted"]
               and s["gaussian_random_negative"][3]["block_size"] == 2
               and abs(s["gaussian_random_negative"][3]["rel_error"]
                       - math.sqrt(0.5)) <= 0.03),
        "C6": results["matvec_max_diff"] < 1e-9,
        "C7": results["certificate_diff"] < 1e-12,
        "C8": plan.storage_bytes == 16 + (64 * 64 // 8) * 2 < plan.dense_bytes,
    }
    results["checks"] = checks
    results["all_criteria_pass"] = all(checks.values())
    # Declared geometry arithmetic (NOT a measurement): IF a 4096x4096 fp16
    # matrix were block-circulant with b=16, storage would be 1/16 of dense.
    results["geometry_arithmetic_not_measured"] = {
        "shape": "4096x4096", "block_size": 16,
        "dense_bytes_fp16": 4096 * 4096 * 2,
        "factorized_bytes_fp16": 16 + (4096 * 4096 // 16) * 2}
    print(json.dumps(results, indent=2))
    with open("benchmark_block_circulant.json", "w") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
    assert results["all_criteria_pass"], checks


if __name__ == "__main__":
    main()
