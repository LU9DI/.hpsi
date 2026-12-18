"""Synthetic, labelled evidence for exact tile deduplication (night63).

Criteria are declared here, before measurement.  All data is synthetic
(seeded PRNG); no model was downloaded or run (downloaded_bytes=0) and no
quality/latency claim is made -- reconstruction is byte-exact by
construction and checked, the only measured quantity is encoded size.
"""

import json
import random

from hpsi.tile_dedup import TileDedupError, decode_container, encode_tiles

# Pre-declared criteria.
C1_EXACT_ROUNDTRIP_ALL_SCENARIOS = True
C2_PLANTED_MAX_RATIO = 0.40        # duplicates+near-duplicates must save >=60%
C3_RANDOM_MUST_BE_REFUSED = True   # only_if_saves refuses duplicate-free data
C4_RANDOM_FORCED_MAX_EXPANSION = 0.03
C5_ZERO_MIX_MAX_RATIO = 0.60
C6_LOW_ENTROPY_NO_DUP_MUST_BE_REFUSED = True
C7_DETERMINISTIC_SERIALIZE = True


def planted(seed, n_bases, repeats, tile_len, max_mut):
    rng = random.Random(seed)
    bases = [bytes(rng.randrange(256) for _ in range(tile_len))
             for _ in range(n_bases)]
    tiles = []
    for base in bases:
        for _ in range(repeats):
            tile = bytearray(base)
            for _ in range(rng.randrange(max_mut + 1)):
                tile[rng.randrange(tile_len)] = rng.randrange(256)
            tiles.append(bytes(tile))
    rng.shuffle(tiles)
    return tiles


def scenario(name, tiles):
    forced = encode_tiles(tiles, enabled=True, only_if_saves=False)
    stats = forced.stats()
    refused = False
    try:
        encode_tiles(tiles, enabled=True)
    except TileDedupError:
        refused = True
    parsed = decode_container(forced.serialize(), enabled=True)
    return {
        "name": name,
        "n_tiles": stats.n_tiles,
        "tile_len": stats.tile_len,
        "n_unique": stats.n_unique,
        "residual_refs": stats.residual_refs,
        "residual_entries": stats.residual_entries,
        "original_bytes": stats.original_bytes,
        "encoded_bytes": stats.encoded_bytes,
        "ratio": round(stats.ratio, 6),
        "refused_by_only_if_saves": refused,
        "exact_roundtrip": parsed.decode_all() == tuple(tiles),
        "deterministic": forced.serialize()
        == encode_tiles(tiles, enabled=True, only_if_saves=False).serialize(),
    }


def main():
    rng = random.Random(20261218)
    scenarios = [
        scenario("planted_duplicates_and_near_duplicates",
                 planted(1, n_bases=64, repeats=8, tile_len=256, max_mut=4)),
        scenario("iid_random_no_duplicates",
                 [bytes(rng.randrange(256) for _ in range(256))
                  for _ in range(256)]),
        scenario("zero_padding_mix",
                 [bytes(256)] * 128
                 + [bytes(rng.randrange(256) for _ in range(256))
                    for _ in range(128)]),
        # Low entropy (16 symbols) but tiles still differ in ~94% of
        # positions: entropy alone must not be mistaken for duplication.
        scenario("low_entropy_no_duplicates",
                 [bytes(rng.randrange(16) for _ in range(256))
                  for _ in range(256)]),
        scenario("exact_duplicates_only",
                 planted(2, n_bases=32, repeats=16, tile_len=256, max_mut=0)),
    ]
    by_name = {s["name"]: s for s in scenarios}
    checks = {
        "C1_exact_roundtrip_all": all(s["exact_roundtrip"] for s in scenarios),
        "C2_planted_ratio_le_0.40":
            by_name["planted_duplicates_and_near_duplicates"]["ratio"]
            <= C2_PLANTED_MAX_RATIO,
        "C3_random_refused":
            by_name["iid_random_no_duplicates"]["refused_by_only_if_saves"]
            is C3_RANDOM_MUST_BE_REFUSED,
        "C4_random_forced_expansion_le_3pct":
            by_name["iid_random_no_duplicates"]["ratio"]
            <= 1.0 + C4_RANDOM_FORCED_MAX_EXPANSION,
        "C5_zero_mix_ratio_le_0.60":
            by_name["zero_padding_mix"]["ratio"] <= C5_ZERO_MIX_MAX_RATIO,
        "C6_low_entropy_refused":
            by_name["low_entropy_no_duplicates"]["refused_by_only_if_saves"]
            is C6_LOW_ENTROPY_NO_DUP_MUST_BE_REFUSED,
        "C7_deterministic": all(s["deterministic"] for s in scenarios),
    }
    report = {
        "evidence": "synthetic labelled, seeded PRNG, no model",
        "downloaded_bytes": 0,
        "scenarios": scenarios,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }
    with open("benchmark_tile_dedup.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    print(json.dumps(report, indent=2))
    if not report["all_checks_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
