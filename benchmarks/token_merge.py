"""Synthetic benchmark for prefill token merging. downloaded_bytes=0.

Pre-declared criteria (fixed before measuring):
  C1 invariants: groups partition indices, mass preserved, every
     merged pair cosine >= floor, on every workload.
  C2 clustered (near-duplicate) prompt, floor 0.95, ratio cap 0.25:
     token reduction >= 20% in one round.
  C3 dissimilar prompt, floor 0.95: merges == 0 (fail-safe no-op).
  C4 reconstruction MSE (unmerge vs original) on clustered <= 1e-3
     per element; and forcing merges on dissimilar tokens (floor -1)
     is >= 100x worse -- the floor is what makes this safe-ish.

Workloads are synthetic assumptions, NOT real activations. KV-byte
figures are arithmetic illustrations with labelled dimensions, not
measurements. No quality/latency/7B claim.
"""

import json
import random

from hpsi.token_merge import TokenMerger

DIM, N = 64, 512


def clustered(clusters=32, noise=0.01, seed=11):
    rng = random.Random(seed)
    bases = [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(clusters)]
    out = []
    for _ in range(N):
        base = bases[rng.randrange(clusters)]  # one cluster per token
        out.append([base[d] + rng.gauss(0, noise) for d in range(DIM)])
    return out


def dissimilar(seed=13):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(DIM)] for _ in range(N)]


def recon_mse(orig, result):
    back = result.unmerge()
    return sum(
        (back[i][d] - orig[i][d]) ** 2 for i in range(len(orig)) for d in range(DIM)
    ) / (len(orig) * DIM)


def invariants(orig, result, floor):
    flat = sorted(i for g in result.groups for i in g)
    return (
        flat == list(range(len(orig)))
        and abs(sum(result.sizes) - len(orig)) < 1e-9
        and (result.min_merged_cosine is None or result.min_merged_cosine >= floor)
    )


def run(name, toks, floor, ratio=0.25):
    r = TokenMerger(enabled=True, max_merge_ratio=ratio, min_cosine=floor).merge(toks)
    return {
        "workload": name,
        "floor": floor,
        "tokens_in": r.tokens_in,
        "tokens_out": r.tokens_out,
        "merges": r.merges,
        "reduction_pct": round(100.0 * r.merges / r.tokens_in, 2),
        "min_merged_cosine": r.min_merged_cosine,
        "recon_mse_per_element": recon_mse(toks, r),
        "invariants_ok": invariants(toks, r, floor),
    }


def main():
    cl, di = clustered(), dissimilar()
    rows = [
        run("clustered_floor0.95", cl, 0.95),
        run("clustered_floor0.99", cl, 0.99),
        run("dissimilar_floor0.95", di, 0.95),
        run("dissimilar_forced_floor-1", di, -1.0),  # honest negative
        run("clustered_two_rounds_r1", cl, 0.95),
    ]
    # Second round on round-1 output (sizes carried over).
    m = TokenMerger(enabled=True, max_merge_ratio=0.25, min_cosine=0.95)
    r1 = m.merge(cl)
    r2 = m.merge([list(t) for t in r1.tokens], sizes=list(r1.sizes))
    two_round = {
        "tokens_in": N,
        "tokens_out": r2.tokens_out,
        "reduction_pct": round(100.0 * (N - r2.tokens_out) / N, 2),
        "mass_preserved": abs(sum(r2.sizes) - N) < 1e-9,
    }
    # Arithmetic illustration only: KV bytes/token for a labelled
    # hypothetical config (28 layers, 4 KV heads, head_dim 128, fp16,
    # K+V). Not a model measurement.
    kv_per_token = 28 * 4 * 128 * 2 * 2
    saved = (N - rows[0]["tokens_out"]) * kv_per_token
    c1 = all(r["invariants_ok"] for r in rows)
    c2 = rows[0]["reduction_pct"] >= 20.0
    c3 = rows[2]["merges"] == 0
    c4 = rows[0]["recon_mse_per_element"] <= 1e-3 and (
        rows[3]["recon_mse_per_element"] >= 100 * rows[0]["recon_mse_per_element"]
    )
    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "dim": DIM,
        "n_tokens": N,
        "rows": rows,
        "two_rounds_clustered": two_round,
        "kv_arithmetic_illustration": {
            "assumed_config": "28 layers, 4 KV heads, head_dim 128, fp16 K+V",
            "kv_bytes_per_token": kv_per_token,
            "kv_bytes_saved_round1_clustered": saved,
        },
        "criteria": {"C1": c1, "C2": c2, "C3": c3, "C4": c4},
        "all_criteria_pass": c1 and c2 and c3 and c4,
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_token_merge.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
