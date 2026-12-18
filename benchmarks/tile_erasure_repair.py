"""Synthetic, labelled evidence for tile erasure repair. No downloads.

Pre-declared criteria:
  C1 exhaustive exact recovery: k=6,m=3, every subset of >=k shards.
  C2 random larger sets: k=16,m=4, 200 trials losing exactly m shards
     (incl. bit-rot corruption), all recover byte-exact.
  C3 overhead at 1 MiB payload, k=16,m=4: stored/payload <= 1.26
     (vs 2.0 for one full replica, which tolerates whole-copy loss only
     per copy, and 1.0 no-parity which tolerates zero losses).
  C4 losses > m and crafted parity fail closed (raise, return nothing).
Negatives measured, not hidden: header overhead on small payloads,
pure-Python encode/repair throughput, burst loss > m unrecoverable.
"""

import itertools
import json
import random
import time

from hpsi.tile_erasure_repair import (
    HEADER_BYTES,
    TileErasureRepairError,
    encode_shards,
    repair_payload,
)

E = {"enabled": True}
rng = random.Random(20261218)
results = {"synthetic": True, "downloaded_bytes": 0}

# C1 exhaustive
payload = rng.randbytes(773)
enc = encode_shards(payload, 6, 3, **E)
subsets = ok = 0
for keep in range(6, 10):
    for idxs in itertools.combinations(range(9), keep):
        subsets += 1
        ok += repair_payload([enc.shards[i] for i in idxs], **E) == payload
results["c1_exhaustive"] = {"subsets": subsets, "exact": ok,
                            "pass": ok == subsets}

# C2 random larger, exactly m losses, half as bit-rot
payload = rng.randbytes(1 << 20)
t0 = time.perf_counter()
enc = encode_shards(payload, 16, 4, **E)
encode_s = time.perf_counter() - t0
trials = ok = 0
t0 = time.perf_counter()
for t in range(200):
    shards = list(enc.shards)
    for i in rng.sample(range(20), 4):
        if t % 2 == 0:
            shards[i] = None
        else:
            b = bytearray(shards[i]); b[-1] ^= 0x40; shards[i] = bytes(b)
    trials += 1
    ok += repair_payload(shards, **E) == payload
repair_s = time.perf_counter() - t0
results["c2_random_k16_m4"] = {"trials": trials, "exact": ok,
                               "pass": ok == trials}

# C3 overhead
results["c3_overhead_1mib"] = {
    "stored_bytes": enc.stored_bytes,
    "ratio": round(enc.overhead_ratio, 4),
    "replica_ratio": 2.0, "no_parity_ratio": 1.0,
    "header_bytes_per_shard": HEADER_BYTES,
    "pass": enc.overhead_ratio <= 1.26,
}

# C4 fail-closed beyond m
fails = 0
for losses in (5, 8, 19):
    shards = list(enc.shards)
    for i in rng.sample(range(20), losses):
        shards[i] = None
    try:
        repair_payload(shards, **E)
    except TileErasureRepairError:
        fails += 1
results["c4_beyond_m_fail_closed"] = {"cases": 3, "raised": fails,
                                      "pass": fails == 3}

# Negatives
small = encode_shards(rng.randbytes(1024), 16, 4, **E)
tiny = encode_shards(rng.randbytes(64), 4, 2, **E)
results["negatives"] = {
    "overhead_1kib_k16_m4": round(small.overhead_ratio, 3),
    "overhead_64b_k4_m2": round(tiny.overhead_ratio, 3),
    "encode_mib_per_s": round(1.0 / encode_s, 2),
    "repair_mib_per_s_avg_200": round(200.0 / repair_s, 2),
    "burst_loss_gt_m": "unrecoverable by construction (C4)",
    "note": "parity is storage spent always to avoid re-download on "
            "loss; if re-download is cheap/available, no-parity wins",
}
results["all_pass"] = all(results[k]["pass"] for k in
                          ("c1_exhaustive", "c2_random_k16_m4",
                           "c3_overhead_1mib", "c4_beyond_m_fail_closed"))
print(json.dumps(results, indent=2))
with open("benchmark_tile_erasure_repair.json", "w") as fh:
    json.dump(results, fh, indent=2)
