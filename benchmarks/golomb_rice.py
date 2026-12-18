"""Synthetic evidence for Golomb-Rice shadow slice. Seed 87, no model.

Predeclared criteria:
  C1 exact roundtrip on every synthetic distribution (lossless or fail).
  C2 geometric gaps (p=0.1, mean 9): suggested-k bits/value within
     [entropy, entropy + 0.6] and below LEB128 varint and fixed-16.
  C3 honest negatives: uniform [0,65535] expands vs fixed-16; a single
     huge outlier at small k costs far more than varint; suggested k is
     within 0.15 bit/value of the oracle best fixed k (heuristic gap
     reported, not hidden).
All data synthetic and labelled; downloaded_bytes=0.
"""

import json
import math
import random

from hpsi.golomb_rice import decode, encode, encoded_bit_length, suggest_k


def geometric(rng, p, n):
    return [int(math.log(1.0 - rng.random()) / math.log(1.0 - p))
            for _ in range(n)]


def leb128_bits(vals):
    return sum(8 * max(1, (v.bit_length() + 6) // 7) for v in vals)


def main():
    rng = random.Random(87)
    n = 4096
    gaps = geometric(rng, 0.1, n)          # sparse-nonzero gaps, mean ~9
    uniform = [rng.randrange(0, 65536) for _ in range(n)]
    zeros = [0] * n
    outlier = [1] * (n - 1) + [(1 << 20)]

    # C1 exact roundtrip everywhere
    c1 = True
    for vals in (gaps, uniform, zeros, outlier):
        k = suggest_k(vals, enabled=True)
        c1 &= decode(encode(vals, k, enabled=True), enabled=True) == vals

    # C2 geometric efficiency vs entropy and baselines
    p = 0.1
    entropy = (-(p * math.log2(p) + (1 - p) * math.log2(1 - p))) / p
    k_sug = suggest_k(gaps, enabled=True)
    rice_bpv = encoded_bit_length(gaps, k_sug, enabled=True) / n
    varint_bpv = leb128_bits(gaps) / n
    oracle_bpv = min(encoded_bit_length(gaps, k, enabled=True)
                     for k in range(0, 17)) / n
    c2 = (entropy <= rice_bpv <= entropy + 0.6
          and rice_bpv < varint_bpv and rice_bpv < 16.0)

    # C3 negatives
    k_uni = suggest_k(uniform, enabled=True)
    uniform_bpv = encoded_bit_length(uniform, k_uni, enabled=True) / n
    outlier_rice = encoded_bit_length(outlier, 1, enabled=True)
    outlier_varint = leb128_bits(outlier)
    heuristic_gap = rice_bpv - oracle_bpv
    c3 = (uniform_bpv > 16.0 and outlier_rice > 10 * outlier_varint
          and heuristic_gap <= 0.15)

    result = {
        "synthetic": True,
        "seed": 87,
        "downloaded_bytes": 0,
        "n": n,
        "geometric_p": p,
        "entropy_bits_per_value": round(entropy, 4),
        "suggested_k": k_sug,
        "rice_bits_per_value": round(rice_bpv, 4),
        "oracle_best_k_bits_per_value": round(oracle_bpv, 4),
        "heuristic_gap_bits_per_value": round(heuristic_gap, 4),
        "leb128_bits_per_value": round(varint_bpv, 4),
        "fixed16_bits_per_value": 16.0,
        "uniform_rice_bits_per_value": round(uniform_bpv, 4),
        "outlier_rice_bits_k1": outlier_rice,
        "outlier_leb128_bits": outlier_varint,
        "zeros_bits_per_value_k0": encoded_bit_length(zeros, 0,
                                                      enabled=True) / n,
        "C1_exact_roundtrip": bool(c1),
        "C2_geometric_efficiency": bool(c2),
        "C3_honest_negatives": bool(c3),
    }
    print(json.dumps(result, indent=2))
    with open("benchmark_golomb_rice.json", "w") as fh:
        json.dump(result, fh, indent=2)
    assert c1 and c2 and c3, "predeclared criterion failed"


if __name__ == "__main__":
    main()
