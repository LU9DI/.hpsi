"""Synthetic benchmark, criteria PRE-DECLARED before running:

C1 exactness: roundtrip + access(i) for all i, 3 regimes -> exact.
C2 sparse win: n=4096, universe=409600 (density 1%): total bytes
   <= 0.35x uint32 array AND <= 0.12x bitmap.
C3 NEGATIVE (expected): dense density 50% loses to bitmap (>1.2x).
C4 NEGATIVE (expected): clustered consecutive indices under a huge
   universe lose to delta-varint (>1.5x) -- global l is the price of
   the distribution-free bound + random access.
C5 bound: payload bits/index <= l + 2.6 in sparse regime (directory
   0.5 bit/index + unary slack), header/checksum reported separately.
Exploratory: delta-varint size in the sparse iid regime (sequential
only, no random access) for honest comparison. downloaded_bytes=0.
"""
import json
import random

from hpsi.elias_fano_index import access_index, decode_indices, describe, encode_indices

E = {"enabled": True}


def delta_varint_bytes(xs):
    def varint(v):
        n = 1
        while v >= 128:
            v >>= 7
            n += 1
        return n
    if not xs:
        return 0
    return varint(xs[0]) + sum(varint(b - a - 1) for a, b in zip(xs, xs[1:]))


def regime(xs, universe):
    blob = encode_indices(xs, universe, **E)
    d = describe(blob, **E)
    exact = decode_indices(blob, **E) == tuple(xs) and all(
        access_index(blob, i, **E) == x for i, x in enumerate(xs))
    return {**d, "exact_roundtrip_and_access": exact,
            "delta_varint_bytes": delta_varint_bytes(xs),
            "ratio_vs_uint32": len(blob) / (4 * len(xs)),
            "ratio_vs_bitmap": len(blob) / ((universe + 7) // 8),
            "ratio_vs_delta_varint": len(blob) / delta_varint_bytes(xs)}


def main():
    rng = random.Random(93)
    sparse = sorted(rng.sample(range(409600), 4096))
    dense = sorted(rng.sample(range(8192), 4096))
    clustered = list(range(512))
    out = {
        "label": "synthetic, downloaded_bytes=0, no model/quality claim",
        "sparse_1pct": regime(sparse, 409600),
        "dense_50pct": regime(dense, 8192),
        "clustered_huge_universe": regime(clustered, 512 * 100000),
    }
    s, dn, c = out["sparse_1pct"], out["dense_50pct"], out["clustered_huge_universe"]
    payload_bpi = 8 * (s["high_bytes"] + s["low_bytes"]
                       + s["directory_bytes"]) / s["n"]
    out["criteria"] = {
        "C1_exact_all_regimes": all(r["exact_roundtrip_and_access"]
                                    for r in (s, dn, c)),
        "C2_sparse_win": s["ratio_vs_uint32"] <= 0.35
        and s["ratio_vs_bitmap"] <= 0.12,
        "C3_negative_dense_loses_bitmap": dn["ratio_vs_bitmap"] > 1.2,
        "C4_negative_clustered_loses_delta": c["ratio_vs_delta_varint"] > 1.5,
        "C5_payload_bits_per_index": payload_bpi,
        "C5_bound_l_plus_2.6": payload_bpi <= s["l"] + 2.6,
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_elias_fano_index.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
