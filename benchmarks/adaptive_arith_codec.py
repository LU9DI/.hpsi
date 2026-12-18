"""Synthetic evidence for the adaptive order-1 arithmetic codec.

Labelled synthetic data only (seed 96, 8192-byte tiles); no model, no
download, no claim about real tiles, quality, PPL or latency.

Pre-declared criteria (fixed before running):
  C1 exact roundtrip in every scenario
  C2 markov-correlated codes ratio <= 0.40
  C3 iid skewed codes ratio <= 0.55
  C4 uniform random -> stored, overhead <= 16 B
  C5 alternating two codes ratio <= 0.10
  C6 deterministic ramp 0..255 repeated ratio <= 0.70
"""

import json
import random

from hpsi.adaptive_arith_codec import decode_tile, encode_tile

N = 8192


def scenarios() -> dict[str, bytes]:
    rng = random.Random(96)
    value, markov = 16, bytearray()
    for _ in range(N):
        markov.append(value)
        value = max(0, min(31, value + rng.choice((0, 0, 0, 1, -1))))
    skewed = bytes(
        0 if rng.random() < 0.7 else rng.randrange(1, 16) for _ in range(N)
    )
    return {
        "markov_correlated_codes": bytes(markov),
        "iid_skewed_codes": skewed,
        "uniform_random": bytes(rng.randrange(256) for _ in range(N)),
        "alternating_two_codes": b"\x03\x07" * (N // 2),
        "ramp_0_255_repeated": bytes(range(256)) * (N // 256),
    }


def main() -> None:
    results = {}
    for name, data in scenarios().items():
        encoded, stats = encode_tile(data, opt_in=True)
        ok = decode_tile(encoded, opt_in=True) == data
        results[name] = {
            "encoded_bytes": len(encoded),
            "ratio": round(stats.ratio, 4),
            "mode": stats.mode,
            "alphabet_size": stats.alphabet_size,
            "roundtrip_exact": ok,
        }
    criteria = {
        "C1_roundtrip_all": all(r["roundtrip_exact"] for r in results.values()),
        "C2_markov_le_0.40": results["markov_correlated_codes"]["ratio"] <= 0.40,
        "C3_iid_skewed_le_0.55": results["iid_skewed_codes"]["ratio"] <= 0.55,
        "C4_random_stored_overhead_le_16B": (
            results["uniform_random"]["mode"] == "stored"
            and results["uniform_random"]["encoded_bytes"] - N <= 16
        ),
        "C5_alternating_le_0.10": results["alternating_two_codes"]["ratio"] <= 0.10,
        "C6_ramp_le_0.70": results["ramp_0_255_repeated"]["ratio"] <= 0.70,
    }
    report = {
        "evidence": "synthetic, seed 96, 8192-byte tiles, downloaded_bytes=0",
        "scenarios": results,
        "criteria_predeclared": criteria,
        "criteria_passed": f"{sum(criteria.values())}/{len(criteria)}",
    }
    print(json.dumps(report, indent=2))
    with open("benchmark_adaptive_arith_codec.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
