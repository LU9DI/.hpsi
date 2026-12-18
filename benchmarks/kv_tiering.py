"""Synthetic benchmark for exact two-tier KV offload. downloaded_bytes=0.

Pre-declared criteria (fixed before measuring):
  C1 exactness: every get returns the exact bytes put (SHA-256 checked
     inside the store on every get).
  C2 under Zipf-skewed access, hot hit rate >= 50%.
  C3 under Zipf, bytes promoted (cold->hot) <= 25% of the no-tier
     baseline fetch bytes (every access fetched from cold/disk).
Negatives measured on purpose: cyclic scan larger than hot (classic
LRU thrashing) and uniform-random access.  Movement counters are
arithmetic, NOT latency; no speed/quality/7B claim.
"""

import json
import random

from hpsi.kv_tiering import TieredKVStore

BLOCK = 4096
N_BLOCKS = 512
HOT = 64 * BLOCK  # 256 KiB hot tier holds 64 of 512 blocks
COLD = 4 * 1024 * 1024
ACCESSES = 20000
SEED = 20261218


def run(accesses):
    s = TieredKVStore(HOT, COLD, ghost_capacity_entries=64, enabled=True)
    payloads = {i: bytes([i % 251]) * BLOCK for i in range(N_BLOCKS)}
    for i in range(N_BLOCKS):
        s.put(f"blk{i}", payloads[i])
    before = s.stats()
    exact = all(s.get(f"blk{i}") == payloads[i] for i in accesses)
    after = s.stats()
    hot_hits = after.hot_hits - before.hot_hits
    return {
        "accesses": len(accesses),
        "exact": exact,
        "hot_hit_rate": hot_hits / len(accesses),
        "bytes_promoted": after.bytes_promoted - before.bytes_promoted,
        "bytes_evicted": after.bytes_evicted - before.bytes_evicted,
        "baseline_fetch_bytes": len(accesses) * BLOCK,
        "admission_bypasses": after.admission_bypasses - before.admission_bypasses,
        "hot_bytes_end": after.hot_bytes,
        "cold_bytes_end": after.cold_bytes,
    }


def main():
    rng = random.Random(SEED)
    weights = [1.0 / (i + 1) for i in range(N_BLOCKS)]  # Zipf s=1
    zipf = rng.choices(range(N_BLOCKS), weights=weights, k=ACCESSES)
    uniform = [rng.randrange(N_BLOCKS) for _ in range(ACCESSES)]
    cyclic = [i % 128 for i in range(ACCESSES)]  # scan 2x hot capacity

    results = {
        "label": "synthetic, stdlib reference store, downloaded_bytes=0",
        "config": {"block_bytes": BLOCK, "n_blocks": N_BLOCKS,
                   "hot_bytes": HOT, "cold_bytes": COLD, "ghost_entries": 64,
                   "accesses": ACCESSES, "seed": SEED},
        "zipf": run(zipf),
        "uniform_negative": run(uniform),
        "cyclic_scan_negative": run(cyclic),
    }
    z = results["zipf"]
    results["criteria"] = {
        "C1_exact_all_workloads": all(
            r["exact"] for r in (z, results["uniform_negative"],
                                 results["cyclic_scan_negative"])),
        "C2_zipf_hot_hit_rate>=0.50": z["hot_hit_rate"] >= 0.50,
        "C3_zipf_promoted<=25%_baseline":
            z["bytes_promoted"] <= 0.25 * z["baseline_fetch_bytes"],
    }
    results["criteria"]["ALL_PASS"] = all(results["criteria"].values())
    print(json.dumps(results, indent=2))
    with open("benchmark_kv_tiering.json", "w") as fh:
        json.dump(results, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
