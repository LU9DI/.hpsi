"""Synthetic evidence only: seeded deviations, downloaded_bytes=0.

Compares global HKVD selection vs uniform per-chunk recompute (same k)
on residual mean deviation of reused tokens. Includes the honest
negative: with uniform deviations the global selection gains ~nothing,
and residual deviation is a proxy -- not quality/PPL/latency.
"""
import json
import math
import random

from hpsi.cacheblend_reuse import plan_reuse


def uniform_residual(chunks, fraction):
    total = sum(len(c["deviations"]) for c in chunks)
    k = math.ceil(fraction * total)
    # Spread k evenly across chunks, top-deviation within each chunk.
    per, rem = divmod(k, len(chunks))
    reused = []
    for i, c in enumerate(chunks):
        take = per + (1 if i < rem else 0)
        order = sorted(range(len(c["deviations"])),
                       key=lambda t: -c["deviations"][t])
        chosen = set(order[:take])
        reused += [d for t, d in enumerate(c["deviations"]) if t not in chosen]
    return sum(reused) / len(reused) if reused else 0.0


def scenario(name, chunks):
    rows = []
    for frac in (0.05, 0.15, 0.30):
        p = plan_reuse(chunks, frac, kv_bytes_per_token=2048, enabled=True)
        rows.append({
            "recompute_fraction": frac,
            "recompute_tokens": p["recompute_tokens"],
            "reuse_ratio": round(p["reuse_ratio"], 4),
            "global_mean_reused_deviation": round(p["mean_reused_deviation"], 6),
            "uniform_mean_reused_deviation": round(uniform_residual(chunks, frac), 6),
            "max_reused_deviation": round(p["max_reused_deviation"], 6),
            "reused_kv_bytes": p["reused_kv_bytes"],
        })
    return {"scenario": name, "rows": rows}


def main():
    rng = random.Random(79)
    # Skewed: most tokens barely deviate, a few (chunk-boundary-like) a lot.
    skewed = [{"chunk_id": f"rag-{i}",
               "deviations": [rng.expovariate(20.0) for _ in range(256)]}
              for i in range(8)]
    # One hot chunk: deviation concentrated in a single spliced chunk.
    hot = [{"chunk_id": f"rag-{i}",
            "deviations": [rng.expovariate(2.0) if i == 3 else rng.expovariate(50.0)
                           for _ in range(256)]}
           for i in range(8)]
    # Honest negative: uniform deviations -> global selection gains ~0.
    flat = [{"chunk_id": f"rag-{i}", "deviations": [0.05] * 256}
            for i in range(8)]
    out = {
        "kind": "cacheblend_reuse_synthetic_benchmark",
        "downloaded_bytes": 0,
        "quality_claim": False,
        "note": "residual deviation proxy only; no model/KV/quality/latency",
        "scenarios": [scenario("skewed_exp", skewed),
                      scenario("one_hot_chunk", hot),
                      scenario("flat_uniform_negative", flat)],
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_cacheblend_reuse.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
