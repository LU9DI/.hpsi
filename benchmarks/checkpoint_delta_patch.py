"""Synthetic evidence only: seeded code bytes, no model, no download.

Pre-declared criteria:
  identical target ratio < 0.01; 1% changed < 0.10; 5% changed < 0.35;
  uncorrelated target ratio >= 0.95 (honest negative: no gain);
  byte-exact reconstruction in every case.
"""
import json
import random

from hpsi.checkpoint_delta_patch import apply_delta, encode_delta, plan_delta

ON = {"enabled": True}


def codes(n, seed):
    rng = random.Random(seed)
    return bytes(rng.randrange(16) for _ in range(n))


def perturb(base, fraction, seed=11):
    rng = random.Random(seed)
    out = bytearray(base)
    for i in range(len(out)):
        if rng.random() < fraction:
            out[i] = (out[i] + rng.choice((1, 15))) % 16
    return bytes(out)


def main():
    base = codes(1_048_576, 7)  # 1 MiB synthetic quantized codes
    cases = {
        "identical": base,
        "changed_1pct": perturb(base, 0.01),
        "changed_5pct": perturb(base, 0.05),
        "changed_20pct": perturb(base, 0.20),
        "uncorrelated": codes(1_048_576, 2),
    }
    results = {}
    for name, target in cases.items():
        patch = encode_delta(base, target, **ON)
        out, _ = apply_delta(base, patch.data, **ON)
        s = patch.stats
        results[name] = {
            "patch_bytes": s.patch_bytes,
            "ratio_vs_target": round(s.ratio_vs_target, 6),
            "changed_bytes": s.changed_bytes,
            "tiles": {"identical": s.identical_tiles, "sparse": s.sparse_tiles,
                      "dense": s.dense_tiles, "raw": s.raw_tiles},
            "exact": out == target,
        }
    criteria = {
        "identical_ratio_lt_0.01": results["identical"]["ratio_vs_target"] < 0.01,
        "changed_1pct_ratio_lt_0.10": results["changed_1pct"]["ratio_vs_target"] < 0.10,
        "changed_5pct_ratio_lt_0.35": results["changed_5pct"]["ratio_vs_target"] < 0.35,
        "uncorrelated_ratio_gte_0.95_negative": results["uncorrelated"]["ratio_vs_target"] >= 0.95,
        "all_exact": all(r["exact"] for r in results.values()),
    }
    print(json.dumps({
        "evidence": "synthetic seeded code bytes; no model/quality/PPL/latency claim",
        "base_bytes": len(base), "downloaded_bytes": 0, "dense_materialized": 0,
        "cases": results, "criteria": criteria,
        "plan_1pct_of_100MB": plan_delta(
            target_bytes=100_000_000, estimated_changed_fraction=0.01, **ON),
        "plan_90pct_of_100MB": plan_delta(
            target_bytes=100_000_000, estimated_changed_fraction=0.9, **ON),
    }, indent=2))
    assert all(criteria.values()), criteria


if __name__ == "__main__":
    main()
