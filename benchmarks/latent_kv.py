"""Synthetic benchmark for latent KV. Labelled synthetic, downloaded_bytes=0.

Correlated case ASSUMES a calibration basis equal to the true top-r
directions of the synthetic distribution (basis derivation from real
model KV is unmeasured follow-up). Isotropic and short-sequence cases
are honest negatives. Byte figures are the module's fp16 model.
"""
import json
import math
import random

from hpsi.latent_kv import LatentKVCodec

def orthonormal_basis(dim, rank, seed=7):
    rng = random.Random(seed); rows = []
    while len(rows) < rank:
        v = [rng.gauss(0, 1) for _ in range(dim)]
        for b in rows:
            d = sum(a * c for a, c in zip(v, b))
            v = [a - d * c for a, c in zip(v, b)]
        n = math.sqrt(sum(a * a for a in v))
        if n > 1e-9:
            rows.append(tuple(a / n for a in v))
    return rows

DIM, RANK, SEQ, TOL = 128, 16, 4096, 0.10


def correlated_tokens(basis_full, n, rng):
    # Coefficients decay geometrically across all DIM directions;
    # small isotropic noise on top.
    tokens = []
    for _ in range(n):
        x = [rng.gauss(0, 0.005) for _ in range(DIM)]
        for i, b in enumerate(basis_full[:48]):
            c = rng.gauss(0, 0.80 ** i)
            for k in range(DIM):
                x[k] += c * b[k]
        tokens.append(x)
    return tokens


def run_case(name, tokens, codec):
    entries = [codec.encode(x) for x in tokens]
    plan = codec.resident_bytes(entries)
    rel = [e.residual_norm / e.vector_norm for e in entries
           if e.vector_norm > 0]
    return {"case": name, **plan,
            "max_rel_residual_stored": max(rel) if rel else 0.0,
            "mean_rel_residual_stored":
                sum(rel) / len(rel) if rel else 0.0}


def main():
    rng = random.Random(20261218)
    full = orthonormal_basis(DIM, 48, seed=11)
    codec = LatentKVCodec(full[:RANK], enabled=True,
                          max_rel_residual=TOL)
    corr = correlated_tokens(full, SEQ, rng)
    iso = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(SEQ)]
    results = [
        run_case("correlated_seq4096_basis_is_true_top_r",
                 corr, codec),
        run_case("isotropic_seq4096_negative", iso, codec),
        run_case("correlated_seq16_negative_basis_amortisation",
                 corr[:16], codec),
    ]
    ok = (results[0]["ratio_vs_fp16"] < 0.25
          and results[0]["exact_fallback_tokens"] < 0.02 * SEQ
          and results[0]["max_rel_residual_stored"] <= TOL + 1e-12
          and results[1]["exact_fallback_tokens"] > 0.99 * SEQ
          and results[1]["ratio_vs_fp16"] > 1.0
          and results[2]["ratio_vs_fp16"] > 1.0)
    out = {"synthetic": True, "downloaded_bytes": 0,
           "dim": DIM, "rank": RANK, "tol_rel": TOL,
           "verdict": "PASSOU" if ok else "FALHOU",
           "results": results,
           "non_claims": ["no real KV measured; basis=assumed true "
                          "top-r of synthetic distribution",
                          "bytes are fp16 accounting model, not "
                          "measured container/latency",
                          "no quality claim: tolerance is caller-set, "
                          "effect on model output unmeasured"]}
    with open("benchmark_latent_kv.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
