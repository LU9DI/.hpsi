# Tiled GQA attention with online softmax (2026-12-18, opt-in)

## Bottleneck
Both attention paths materialize the full score matrix:
`gqa_attention` builds `[heads, seq, seq]` and `np.repeat`s K/V to
every Q head; queued KV prefill builds `[block, kv_heads, group,
total]`. At 28 Q heads, dense scores are 7.5 GB at seq 8192 and
120 GB at seq 32768 (float32) — context length dies on scores, not
weights/KV.

## Slice
`hpsi/qwen_attn_tiled.py`: query-block x KV-block online softmax,
causal + optional sliding window, `q_start` for chunked prefill /
decode against cached prefix, fully-masked tiles skipped, K/V never
repeated per Q head, peak score residency one
`[group, q_block, kv_block]` tile (114,688 B at 64x64, group 7),
`dense_scores_bytes_materialized=0`. Exact softmax attention —
differs from dense only by float32 summation order (max err
7.2e-07 vs oracle, synthetic seq 512, real head geometry).
Fail-closed validation before any tile. Nothing imports it yet;
defaults unchanged; wiring into adapter/KV/generate is separate.

## Non-claims
Synthetic only, downloaded_bytes=0, no quality/wall-clock claim,
Qwen2.5-7B NOT running (cloud/Kaggle gate of Lucas), G9
PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root license = Lucas.
