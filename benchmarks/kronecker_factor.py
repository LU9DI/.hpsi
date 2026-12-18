"""Synthetic benchmark for night70 Kronecker-sum factorization.

SYNTHETIC ONLY: planted Kronecker structure + Gaussian noise, fixed seed.
downloaded_bytes=0, no model, no quality/PPL/latency claim.  Criteria
C1-C9 are declared below BEFORE any measurement is taken.
"""
import json
import random

from hpsi.kronecker_factor import (
    KroneckerRefused, kronecker_matvec, plan_kronecker, storage_bytes,
    verify_certificate,
)

SEED = 20261218
# --- Pre-declared criteria (fixed before measuring) ---
C1_RANK1_TERMS = 1
C2_RANK3_TERMS = 3
C3_EXACT_ERR_MAX = 1e-12        # planted exact structure, target 0
C4_NOISE001_TERMS_AT_1PCT = 2   # rank2 + sigma=0.01 noise, target 0.01
C5_NOISE005_REFUSED_AT_1PCT = True   # rank2 + sigma=0.05, target 0.01
C6_RANDOM_REFUSED_AT_10PCT = True    # generic dense matrix, target 0.10
C7_RANDOM_TERMS_AT_50PCT_MIN = 8     # even at 50% error, many terms
C8_MATVEC_MAX_DIFF = 1e-9
C9_CERT_RECOMPUTE_DIFF_MAX = 1e-12


def kron(A, B):
    return [[A[i1][j1] * B[i2][j2]
             for j1 in range(len(A[0])) for j2 in range(len(B[0]))]
            for i1 in range(len(A)) for i2 in range(len(B))]


def add(*Ms):
    return [[sum(M[i][j] for M in Ms) for j in range(len(Ms[0][0]))]
            for i in range(len(Ms[0]))]


def rand_mat(rng, r, c, scale=1.0):
    return [[rng.gauss(0, scale) for _ in range(c)] for _ in range(r)]


def scenario(name, W, target):
    try:
        p = plan_kronecker(W, 4, 4, target, enabled=True)
        return {"scenario": name, "target": target, "terms": len(p.terms),
                "exact_rel_error": p.exact_rel_error,
                "dense_bytes": p.dense_bytes,
                "factorized_bytes": p.factorized_bytes,
                "storage_ratio": p.storage_ratio, "refused": False}
    except KroneckerRefused as e:
        return {"scenario": name, "target": target, "refused": True,
                "reason": str(e)}


def main():
    results = []

    rng = random.Random(SEED)
    W1 = kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8))
    results.append(scenario("rank1-planted-32x32", W1, 0.0))

    rng = random.Random(SEED)
    W3 = add(*[kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8)) for _ in range(3)])
    results.append(scenario("rank3-planted-32x32", W3, 0.0))

    W_id = [[1.0 if i == j else 0.0 for j in range(32)] for i in range(32)]
    results.append(scenario("identity-32x32", W_id, 0.0))

    for sigma, targets in ((0.01, (0.0, 0.01)), (0.05, (0.01, 0.05))):
        rng = random.Random(SEED)
        W = add(kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8)),
                kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8)),
                rand_mat(rng, 32, 32, sigma))
        for t in targets:
            results.append(scenario(f"rank2+noise-sigma{sigma}", W, t))

    rng = random.Random(SEED)
    W_rand = rand_mat(rng, 32, 32)
    for t in (0.01, 0.10, 0.50):
        results.append(scenario("random-gaussian-negative", W_rand, t))

    # Matvec vs dense + certificate recomputation on the noise scenario.
    rng = random.Random(SEED)
    W = add(kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8)),
            kron(rand_mat(rng, 4, 4), rand_mat(rng, 8, 8)),
            rand_mat(rng, 32, 32, 0.01))
    plan = plan_kronecker(W, 4, 4, 0.01, enabled=True)
    x = [rng.gauss(0, 1) for _ in range(32)]
    got = kronecker_matvec(plan, x, enabled=True)
    from hpsi_kronecker_factor import reconstruct
    approx = reconstruct(plan, enabled=True)
    want = [sum(approx[i][j] * x[j] for j in range(32)) for i in range(32)]
    matvec_diff = max(abs(a - b) for a, b in zip(got, want))
    cert = verify_certificate(W, plan, 0.01, enabled=True)
    cert_diff = abs(cert - plan.exact_rel_error)

    # Declared-geometry storage arithmetic ONLY (not a measurement):
    # if a 4096x4096 fp16 matrix happened to be Kronecker-rank 4 at
    # 64x64/64x64 factors, storage would be as below.  Whether any real
    # weight matrix has such structure is NOT measured here.
    dense_big, fact_big = storage_bytes(4096, 4096, 64, 64, 4, 2, enabled=True)

    by = {(r["scenario"], r["target"]): r for r in results}
    checks = {
        "C1_rank1_terms": by[("rank1-planted-32x32", 0.0)]["terms"] == C1_RANK1_TERMS,
        "C2_rank3_terms": by[("rank3-planted-32x32", 0.0)]["terms"] == C2_RANK3_TERMS,
        "C3_exact_err": all(
            by[(s, 0.0)]["exact_rel_error"] <= C3_EXACT_ERR_MAX
            for s in ("rank1-planted-32x32", "rank3-planted-32x32", "identity-32x32")),
        "C4_noise001_terms": by[("rank2+noise-sigma0.01", 0.01)]["terms"] == C4_NOISE001_TERMS_AT_1PCT,
        "C5_noise005_refused_1pct": by[("rank2+noise-sigma0.05", 0.01)]["refused"] is C5_NOISE005_REFUSED_AT_1PCT,
        "C6_random_refused_10pct": by[("random-gaussian-negative", 0.10)]["refused"] is C6_RANDOM_REFUSED_AT_10PCT,
        "C7_random_terms_50pct": by[("random-gaussian-negative", 0.50)]["terms"] >= C7_RANDOM_TERMS_AT_50PCT_MIN,
        "C8_matvec_diff": matvec_diff <= C8_MATVEC_MAX_DIFF,
        "C9_cert_recompute_diff": cert_diff <= C9_CERT_RECOMPUTE_DIFF_MAX,
    }
    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "seed": SEED,
        "geometry": "32x32, m1=n1=4, m2=n2=8, fp16 accounting",
        "results": results,
        "matvec_max_diff_vs_reconstructed": matvec_diff,
        "certificate_recompute_diff": cert_diff,
        "declared_geometry_arithmetic_only": {
            "shape": "4096x4096 fp16, factors 64x64+64x64, 4 terms (hypothetical)",
            "dense_bytes": dense_big, "factorized_bytes": fact_big,
            "storage_ratio": fact_big / dense_big,
        },
        "criteria": checks,
        "all_criteria_pass": all(checks.values()),
    }
    with open("benchmark_kronecker_factor.json", "w") as f:
        json.dump(out, f, indent=2)
    for r in results:
        if r["refused"]:
            print(f"{r['scenario']:28s} target={r['target']:<5} REFUSED ({r['reason']})")
        else:
            print(f"{r['scenario']:28s} target={r['target']:<5} terms={r['terms']} "
                  f"err={r['exact_rel_error']:.3e} ratio={r['storage_ratio']:.4f}")
    print(f"matvec_diff={matvec_diff:.3e} cert_diff={cert_diff:.3e}")
    print(f"criteria: {checks}")
    print("ALL PASS" if out["all_criteria_pass"] else "CRITERIA FAILED")


if __name__ == "__main__":
    main()
