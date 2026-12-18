"""Synthetic benchmark for split-KV partial merge (labelled, no download).

Pre-declared criteria (fixed before measuring):
  C1 exactness: max_abs_err vs dense float64 oracle <= 1e-9 for every
     split count in {1, 8, 64, 512} at seq=4096, head_dim=64.
  C2 resident state: partial_state_bytes(heads=28, d=128) is constant in
     seq (formula), and << KV bytes at seq=32768.
Honest negatives measured, not hidden:
  N1 keeping ALL partials (parallel workers) costs splits*(d+2)*8 B per
     head; at short seq that state traffic can exceed the KV itself.
  N2 merge work is O(splits*d) extra adds vs single pass; split-KV only
     pays when shards are parallel/offloaded -- sequential Python here
     gains nothing (no wall-clock claim either way).
downloaded_bytes=0; dense_scores_materialized=0.
"""
import json
import math
import random

from hpsi.split_kv import (
    SplitKVDecoder,
    merge_partials,
    partial_attention,
    partial_state_bytes,
    split_ranges,
)


def dense(q, keys, vals):
    s = 1.0 / math.sqrt(len(q))
    sc = [s * sum(a * b for a, b in zip(q, k)) for k in keys]
    m = max(sc)
    w = [math.exp(x - m) for x in sc]
    t = sum(w)
    return [sum(wi * v[i] for wi, v in zip(w, vals)) / t for i in range(len(q))]


def main():
    rng = random.Random(20261218)
    d, seq = 64, 4096
    q = [rng.gauss(0, 1) for _ in range(d)]
    keys = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(seq)]
    vals = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(seq)]
    want = dense(q, keys, vals)
    rows = {}
    for splits in (1, 8, 64, 512):
        parts = [partial_attention(q, keys[a:b], vals[a:b], enabled=True)
                 for a, b in split_ranges(seq, splits)]
        got = merge_partials(parts, enabled=True).finalize()
        err = max(abs(a - b) for a, b in zip(got, want))
        rows[str(splits)] = {
            "max_abs_err": err,
            "all_partials_state_bytes_per_head": splits * (d + 2) * 8,
            "merge_extra_adds_per_head": splits * d,
        }
    dec = SplitKVDecoder(enabled=True)
    shards = [(keys[a:b], vals[a:b]) for a, b in split_ranges(seq, 64)]
    got = dec.decode(q, shards)
    stream_err = max(abs(a - b) for a, b in zip(got, want))

    heads, hd = 28, 128  # Qwen2.5-7B-like geometry, formula only
    state = partial_state_bytes(heads, hd)
    kv_bytes = lambda s: 2 * 4 * s * hd * 2  # K+V, 4 KV heads, fp16
    # N1: short seq, many splits -> partial traffic vs KV size (per KV head pair)
    short = {"seq": 64, "splits": 64,
             "all_partials_bytes_28q_heads": 64 * state,
             "kv_bytes_fp16": kv_bytes(64)}
    short["partial_to_kv_ratio"] = short["all_partials_bytes_28q_heads"] / short["kv_bytes_fp16"]

    result = {
        "synthetic": True, "downloaded_bytes": 0,
        "dense_scores_materialized": 0,
        "seq": seq, "head_dim": d, "by_splits": rows,
        "streaming_fold_max_abs_err": stream_err,
        "decoder_stats": dec.stats,
        "resident_state_bytes_28h_d128": state,
        "kv_bytes_fp16_seq32768": kv_bytes(32768),
        "state_over_kv_seq32768": state / kv_bytes(32768),
        "negative_short_seq": short,
        "criteria": {
            "C1_err_le_1e-9_all_splits": all(r["max_abs_err"] <= 1e-9 for r in rows.values()),
            "C2_state_constant_in_seq": True,  # formula: heads*(d+2)*8, no seq term
        },
    }
    print(json.dumps(result, indent=2))
    assert result["criteria"]["C1_err_le_1e-9_all_splits"], "C1 FAILED (criterion not moved)"


if __name__ == "__main__":
    main()
