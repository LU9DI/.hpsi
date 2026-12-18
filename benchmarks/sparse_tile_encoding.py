"""Synthetic benchmark for adaptive sparse-tile encoding.

Pre-declared criteria (fixed before measuring):
  C1 exactness: roundtrip + sparse_dot == dense dot on every pattern.
  C2 scattered density 0.10 (n=4096): adaptive <= 0.25x dense int8
     bytes AND <= 0.75x naive (value+uint16 index) = 3*nnz bytes.
  C3 clustered density 0.10 (blocks of 32): adaptive <= 0.60x
     fixed-bitmap bytes AND <= 0.12x dense int8 bytes.
  C4 never worse than dense+header: adaptive <= n + 5 bytes at every
     density including 1.0 (chooser falls back to dense).

Negative controls measured and reported, not hidden: density 0.9/1.0
(every sparse format loses; chooser picks dense, saving exactly 0 and
paying the header), a tiny dense tile n=16 (header = +18.75% over raw
bytes), and the int4-dense formula baseline (n/2 bytes): this format
stores int8 codes, so against int4-packed dense scattered tiles only
win below ~37% density (bitmap) -- combining sparse indices with
sub-byte values is future work, not claimed here.

Synthetic data only, fixed seed, downloaded_bytes=0.  Byte counts are
exact (len of encoded blobs); no latency or quality claim.
"""

import json
import random

from hpsi.sparse_tile_encoding import (
    FORMAT_BITMAP,
    FORMAT_NAMES,
    candidate_sizes,
    decode_tile,
    encode_tile,
    encode_tile_as,
    sparse_dot,
)

E = {"enabled": True}
N = 4096
SEED = 20261218


def make_tile(rng, n, density, clustered_block=0):
    codes = [0] * n
    nonzero = [c for c in range(-128, 128) if c]
    if clustered_block:
        starts = list(range(0, n, clustered_block))
        rng.shuffle(starts)
        target = int(round(n * density))
        placed = 0
        for s in starts:
            for i in range(s, min(s + clustered_block, n)):
                if placed >= target:
                    break
                codes[i] = rng.choice(nonzero)
                placed += 1
            if placed >= target:
                break
    else:
        for i in range(n):
            if rng.random() < density:
                codes[i] = rng.choice(nonzero)
    return codes


def measure(rng, label, n, density, clustered_block=0):
    codes = make_tile(rng, n, density, clustered_block)
    nnz = sum(1 for c in codes if c)
    blob = encode_tile(codes, **E)
    sizes = candidate_sizes(codes, **E)
    x = [rng.uniform(-2, 2) for _ in range(n)]
    exact = decode_tile(blob, **E) == codes and abs(
        sparse_dot(blob, x, **E) - sum(c * v for c, v in zip(codes, x))
    ) < 1e-9
    return {
        "label": label,
        "n": n,
        "density_target": density,
        "nnz": nnz,
        "density_actual": round(nnz / n, 4),
        "chosen_format": FORMAT_NAMES[blob[0]],
        "adaptive_bytes": len(blob),
        "candidate_bytes": sizes,
        "dense_int8_bytes": n,
        "dense_int4_formula_bytes": n // 2,
        "naive_value_u16index_bytes": 3 * nnz,
        "ratio_vs_dense_int8": round(len(blob) / n, 4),
        "bits_per_weight": round(8.0 * len(blob) / n, 3),
        "exact": exact,
    }


def main():
    rng = random.Random(SEED)
    rows = []
    for density in (1.0, 0.9, 0.5, 0.25, 0.1, 0.05, 0.01):
        rows.append(measure(rng, f"scattered_p{density}", N, density))
    rows.append(measure(rng, "clustered32_p0.1", N, 0.1, clustered_block=32))
    rows.append(measure(rng, "clustered32_p0.25", N, 0.25, clustered_block=32))
    rows.append(measure(rng, "tiny_dense_n16", 16, 1.0))
    rows.append(measure(rng, "all_zero", N, 0.0))

    by_label = {r["label"]: r for r in rows}
    scattered10 = by_label["scattered_p0.1"]
    clustered10 = by_label["clustered32_p0.1"]
    criteria = {
        "C1_exact_everywhere": all(r["exact"] for r in rows),
        "C2_scattered_p0.1": (
            scattered10["adaptive_bytes"] <= 0.25 * N
            and scattered10["adaptive_bytes"]
            <= 0.75 * scattered10["naive_value_u16index_bytes"]
        ),
        "C3_clustered_p0.1": (
            clustered10["adaptive_bytes"]
            <= 0.60 * clustered10["candidate_bytes"]["bitmap"]
            and clustered10["adaptive_bytes"] <= 0.12 * N
        ),
        "C4_never_worse_than_dense_plus_header": all(
            r["adaptive_bytes"] <= r["n"] + 5 for r in rows
        ),
    }
    verdict = "PASSOU" if all(criteria.values()) else "FALHOU"
    result = {
        "benchmark": "adaptive sparse-tile encoding (synthetic)",
        "seed": SEED,
        "downloaded_bytes": 0,
        "criteria_predeclared": criteria,
        "verdict": verdict,
        "rows": rows,
    }
    with open("benchmark_sparse_tile_encoding.json", "w") as fh:
        json.dump(result, fh, indent=2)
    for r in rows:
        print(
            f"{r['label']:>18} nnz={r['nnz']:>5} fmt={r['chosen_format']:>6} "
            f"bytes={r['adaptive_bytes']:>5} vs_dense={r['ratio_vs_dense_int8']:.3f} "
            f"bpw={r['bits_per_weight']:.2f} cand={r['candidate_bytes']} exact={r['exact']}"
        )
    print(criteria)
    print(verdict)


if __name__ == "__main__":
    main()
