"""Synthetic benchmark: sequence packing vs padded prefill batch.

Pre-declared criteria (fixed before measuring, not moved afterwards):
  C1 exactness: packed attention == per-sequence dense oracle, err <= 1e-9.
  C2 slot saving: packed_slots <= 50% of padded baseline on a skewed
     length distribution (many short prompts, few long).
  C3 packing efficiency: packed_slots <= 1.20 * total_tokens (tail waste
     of first-fit-decreasing stays bounded on this distribution).
Honest negative measured too: homogeneous lengths save exactly 0%.

Synthetic only, seed fixed, downloaded_bytes=0. No latency/quality claim:
slot counts are arithmetic, not timings.
"""

import json
import math
import random

from hpsi.sequence_packing import (
    activation_bytes,
    pack_sequences,
    packed_causal_attention,
    unpack_rows,
)
from tests.test_sequence_packing import dense_causal_attention


def main():
    rng = random.Random(20261218)
    # Skewed prompt lengths: lognormal-ish, clipped to [8, 2048].
    lengths = []
    for _ in range(256):
        n = int(math.exp(rng.gauss(5.0, 1.1)))  # median ~148
        lengths.append(max(8, min(2048, n)))
    max_len = 2048
    batch = pack_sequences(lengths, max_len, enabled=True)
    stats = batch.stats()

    # C1 on a smaller exactness case (same code path).
    d = 16
    case_lengths = [1, 37, 5, 64, 12, 3, 48]
    seqs = []
    for length in case_lengths:
        seqs.append(
            tuple(
                [[rng.gauss(0, 1) for _ in range(d)] for _ in range(length)]
                for _ in range(3)
            )
        )
    case = pack_sequences(case_lengths, 64, enabled=True)
    row_outputs = []
    for row in case.rows:
        q, k, v = [], [], []
        for seg in row:
            sq, sk, sv = seqs[seg.seq_index]
            q += sq
            k += sk
            v += sv
        row_outputs.append(packed_causal_attention(q, k, v, row, enabled=True))
    per_seq = unpack_rows(case, row_outputs)
    max_err = 0.0
    for i, (sq, sk, sv) in enumerate(seqs):
        for got, want in zip(per_seq[i], dense_causal_attention(sq, sk, sv)):
            for a, b in zip(got, want):
                max_err = max(max_err, abs(a - b))

    homogeneous = pack_sequences([512] * 64, 512, enabled=True)

    hidden = 4096
    result = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "seed": 20261218,
        "distribution": "256 prompts, lognormal median~148, clip [8,2048]",
        "stats": stats,
        "activation_bytes_one_buffer_fp16_hidden4096": {
            "packed": activation_bytes(stats["packed_slots"], hidden),
            "padded_baseline": activation_bytes(
                stats["padded_baseline_slots"], hidden
            ),
        },
        "exactness_max_err_vs_dense_oracle": max_err,
        "homogeneous_negative": {
            "packed_slots": homogeneous.packed_slots,
            "padded_baseline_slots": homogeneous.padded_baseline_slots,
            "slot_saving_fraction": homogeneous.slot_saving_fraction,
        },
        "criteria": {
            "C1_err<=1e-9": max_err <= 1e-9,
            "C2_packed<=50%_padded": stats["packed_slots"]
            <= 0.5 * stats["padded_baseline_slots"],
            "C3_packed<=1.20*total_tokens": stats["packed_slots"]
            <= 1.20 * stats["total_tokens"],
        },
    }
    result["all_criteria_pass"] = all(result["criteria"].values())
    print(json.dumps(result, indent=2))
    with open("benchmark_sequence_packing.json", "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()
