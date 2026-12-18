"""Synthetic evidence for LZSS tile codec (night95, seed 95, downloaded_bytes=0).

Criteria PRE-DECLARED here, before any run; failures are reported as-is
(the bar is not moved):
  C1 exact roundtrip in every scenario
  C2 repetitive code tile ratio <= 0.35
  C3 zero/run tile ratio <= 0.05
  C4 uniform-random tile: stored fallback, expansion == header only
  C5 skewed-iid codes (low entropy, no planted substrings) ratio <= 0.90
     -- this is the axis entropy coding (rANS in main) owns; LZSS may fail.
  C6 repeated-phrase tile ratio <= 0.50
No model, no quality/PPL/latency claim. Synthetic bytes only.
"""
import json
import random

from hpsi.lzss_tile_codec import MODE_STORED, decode_tile, encode_tile


def scenario(name, data):
    enc, stats = encode_tile(data, opt_in=True)
    ok = decode_tile(enc, opt_in=True) == data
    return {"name": name, "bytes": len(data), "encoded": len(enc),
            "ratio": round(stats.ratio, 4), "mode": stats.mode,
            "literals": stats.literals, "matches": stats.matches,
            "matched_bytes": stats.matched_bytes, "header": stats.header_bytes,
            "roundtrip_exact": ok}


def main():
    rng = random.Random(95)
    row = bytes(rng.randrange(16) for _ in range(128))
    repetitive = b"".join(
        row if i % 5 else bytes(rng.randrange(16) for _ in range(128))
        for i in range(64))                                   # 8192 B
    runs = b"\x00" * 4096 + b"\x03" * 2048 + b"\x00" * 2048  # 8192 B
    uniform = bytes(rng.randrange(256) for _ in range(8192))
    # Skewed iid: symbol 0 with p=0.7, else uniform 1..15. No planted repeats.
    skewed = bytes(0 if rng.random() < 0.7 else rng.randrange(1, 16)
                   for _ in range(8192))
    phrase = (b"the quick brown fox jumps over the lazy dog. " * 182)[:8192]

    results = [scenario("repetitive_code_tile", repetitive),
               scenario("runs", runs),
               scenario("uniform_random", uniform),
               scenario("skewed_iid_codes", skewed),
               scenario("repeated_phrase", phrase)]
    by = {r["name"]: r for r in results}
    criteria = {
        "C1_roundtrip_all": all(r["roundtrip_exact"] for r in results),
        "C2_repetitive<=0.35": by["repetitive_code_tile"]["ratio"] <= 0.35,
        "C3_runs<=0.05": by["runs"]["ratio"] <= 0.05,
        "C4_random_stored_header_only": (
            by["uniform_random"]["mode"] == MODE_STORED
            and by["uniform_random"]["encoded"]
            == by["uniform_random"]["bytes"] + by["uniform_random"]["header"]),
        "C5_skewed_iid<=0.90": by["skewed_iid_codes"]["ratio"] <= 0.90,
        "C6_phrase<=0.50": by["repeated_phrase"]["ratio"] <= 0.50,
    }
    print(json.dumps({"seed": 95, "downloaded_bytes": 0, "synthetic": True,
                      "scenarios": results, "criteria": criteria,
                      "criteria_passed": f"{sum(criteria.values())}/{len(criteria)}"},
                     indent=2))


if __name__ == "__main__":
    main()
