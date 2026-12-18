"""Synthetic labeled evidence for the Haar wavelet tile slice.

All data is synthetic (fixed seed, generated here); no model, no
download (downloaded_bytes=0), no quality/PPL/latency/7B claim.
Criteria are pre-declared below and reported pass/fail as measured.
"""

import json
import random

from hpsi.wavelet_haar_tile import decode_tile, encode_tile, plan_tile

ROW_LEN, LEVELS, N = 256, 6, 65536


def cases():
    rng = random.Random(20261218)
    yield "constant", bytes([7]) * N
    # Piecewise-constant segments of 32 codes (blocky rows).
    data = bytearray()
    while len(data) < N:
        data.extend([rng.randrange(256)] * 32)
    yield "piecewise32", bytes(data[:N])
    # Smooth random walk per row, steps in {-1, 0, 0, +1}.
    data = bytearray()
    for _ in range(N // ROW_LEN):
        v = rng.randrange(64, 192)
        for _ in range(ROW_LEN):
            data.append(v)
            v = max(0, min(255, v + rng.choice((-1, 0, 0, 1))))
    yield "random_walk", bytes(data)
    # Linear ramp repeating per row: details constant nonzero (hard case).
    yield "ramp", bytes((i % ROW_LEN) for i in range(N))
    # Small-alphabet iid codes (like 4-bit codes stored per byte).
    yield "iid_4bit", bytes(rng.randrange(16) for _ in range(N))
    # Full-range iid codes: no structure to exploit (negative case).
    yield "iid_uniform", bytes(rng.randrange(256) for _ in range(N))
    # Alternating extremes: maximal details (negative case).
    yield "alternating", bytes([0, 255]) * (N // 2)


CRITERIA = [
    ("constant ratio < 0.05", lambda r: r["constant"]["ratio"] < 0.05),
    ("piecewise32 ratio < 0.35", lambda r: r["piecewise32"]["ratio"] < 0.35),
    ("random_walk ratio < 0.85", lambda r: r["random_walk"]["ratio"] < 0.85),
    ("iid_uniform ratio >= 0.99 (negative: no gain)",
     lambda r: r["iid_uniform"]["ratio"] >= 0.99),
    ("alternating ratio >= 0.99 (negative: no gain)",
     lambda r: r["alternating"]["ratio"] >= 0.99),
    ("all reconstructions byte-exact", lambda r: all(
        v["exact"] for v in r.values())),
]


def main():
    results = {}
    for name, data in cases():
        enc = encode_tile(data, row_len=ROW_LEN, levels=LEVELS, enabled=True)
        plan = plan_tile(data, row_len=ROW_LEN, levels=LEVELS, enabled=True)
        results[name] = {
            "mode": enc.mode,
            "encoded_bytes": enc.encoded_bytes,
            "ratio": round(enc.ratio, 4),
            "zero_detail_fraction": round(plan.zero_detail_fraction, 4),
            "sizes": plan.sizes,
            "exact": decode_tile(enc.blob, enabled=True) == data,
        }
    criteria = {label: bool(fn(results)) for label, fn in CRITERIA}
    report = {
        "evidence": "synthetic_labeled",
        "seed": 20261218,
        "tile_codes": N, "row_len": ROW_LEN, "levels": LEVELS,
        "downloaded_bytes": 0,
        "results": results,
        "criteria_predeclared": criteria,
        "all_criteria_pass": all(criteria.values()),
    }
    print(json.dumps(report, indent=2))
    with open("benchmark_wavelet_haar_tile.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    return 0 if report["all_criteria_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
