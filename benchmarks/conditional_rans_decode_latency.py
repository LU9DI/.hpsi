#!/usr/bin/env python3
"""Cold vs warm latency of conditional/spatial rANS decode (modes 1-3).

Lossless, exact roundtrip asserted; synthetic only, not G9 evidence,
no GO claim. Warm = cached per-context tables (per-token regime).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import entropy


def measure(name, decode, expected, reps=50):
    entropy._conditional_tables.cache_clear()
    t0 = time.perf_counter_ns(); cold = decode()
    cold_ns = time.perf_counter_ns() - t0
    assert np.array_equal(cold, expected)
    best = min(_timed(decode) for _ in range(reps))
    assert np.array_equal(decode(), expected)
    n = expected.size
    return {"mode": name, "symbols": n,
            "cold_ns_per_symbol": round(cold_ns / n, 1),
            "warm_ns_per_symbol": round(best / n, 1)}


def _timed(fn):
    t0 = time.perf_counter_ns(); fn()
    return time.perf_counter_ns() - t0


def main():
    rng = np.random.default_rng(20261217)
    codes = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    prev = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    s, f = entropy.encode_plane_conditional(codes, prev)
    ss, fs = entropy.encode_plane_spatial(codes)
    sa, fa = entropy.encode_plane_spatial_above(codes)
    rows = [
        measure("conditional", lambda: entropy.decode_plane_conditional(
            s, f, prev), codes.ravel()),
        measure("spatial_left", lambda: entropy.decode_plane_spatial(
            ss, fs, codes.shape), codes),
        measure("spatial_above", lambda: entropy.decode_plane_spatial_above(
            sa, fa, codes.shape), codes),
    ]
    out = {"synthetic": True, "lossless_exact": True, "rows": rows,
           "note": "not G9 evidence; G9 NOT_APPROVED, FINAL_GO BLOCKED"}
    print(json.dumps(out, indent=2))
    dest = (Path(__file__).parent / "results" /
            "conditional_rans_decode_latency_20261217.json")
    dest.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
