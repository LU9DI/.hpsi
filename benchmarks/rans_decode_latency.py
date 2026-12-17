#!/usr/bin/env python3
"""CPU/latency per symbol of the compressed (rANS) decode path.

Quality is locked by construction: rANS is lossless and the table
cache must return bit-identical codes (asserted). Measures cold
(table build + decode) vs warm (cached tables, the per-token regime
where the same plane freq tables recur) ns/symbol on synthetic
skewed planes. Synthetic only -- not G0/G9 evidence, no GO claim.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import entropy


def measure(size: int, reps: int) -> dict:
    rng = np.random.default_rng(20261217)
    plane = rng.choice(256, size=size,
                       p=np.exp(-np.arange(256) / 24.0) /
                       np.exp(-np.arange(256) / 24.0).sum()).astype(np.uint8)
    stream, freq = entropy.encode_plane(plane)
    entropy._decode_tables.cache_clear()
    t0 = time.perf_counter_ns()
    cold = entropy.decode_plane(stream, freq, size)
    cold_ns = time.perf_counter_ns() - t0
    assert np.array_equal(cold, plane)
    best = None
    for _ in range(reps):
        t0 = time.perf_counter_ns()
        warm = entropy.decode_plane(stream, freq, size)
        dt = time.perf_counter_ns() - t0
        best = dt if best is None else min(best, dt)
    assert np.array_equal(warm, plane)
    return {"symbols": size, "stream_bytes": len(stream),
            "cold_ns_per_symbol": round(cold_ns / size, 1),
            "warm_ns_per_symbol": round(best / size, 1),
            "exact_roundtrip": True}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    result = {"kind": "rans-decode-latency-synthetic", "g9_approved": False,
              "final_go": False,
              "planes": [measure(4096, 20), measure(65536, 5),
                         measure(512 * 2048, 2)]}
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
