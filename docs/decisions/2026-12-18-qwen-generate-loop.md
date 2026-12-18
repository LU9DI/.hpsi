# Decision: end-to-end greedy generation loop (opt-in)

Date: 2026-12-18. Status: local queue only, not pushed (GitHub
approvals expired overnight; nothing forced).

## Context

Queued slices proved each stage alone: streamed embedding, GQA KV
cache with chunked prefill/incremental decode, final-norm + streamed
greedy lm_head. No code composed them into the generation loop a
streamed Qwen2.5-7B run needs, so composition bugs (position drift
across prefill chunks, embedding-cache reuse in decode, final norm on
the wrong row) had no test surface.

## Decision

`hpsi/qwen_generate.py::generate_greedy` composes exactly those
stages: chunked prefill (each chunk traverses all layers, every
per-layer KV cache appends positions in order), one-token decode
steps, EOS stop (included), fail-closed validation before any
provider call or cache allocation. Opt-in; defaults unchanged.
Depends on the queued KV-cache, embedding and lm_head slices landing
first (see publication manifest queue order).

## Evidence (synthetic, downloaded_bytes=0)

Toy geometry (hidden 64, 3 layers, 8 Q / 2 KV heads, vocab 512),
prompt 37, generate 24, prefill chunk 8: token-for-token match with
the naive full-sequence oracle, chunk-size invariance, dense
materialized 0. `benchmarks/results/qwen_generate_loop_20261218.json`,
verdict PASSOU. 8 new tests in `tests/test_qwen_generate.py`.

## Non-claims

Qwen2.5-7B is NOT running; no quality/latency claim; G9
PASS_WITH_RESTRICTIONS and FINAL_GO BLOCKED unchanged; root license
remains Lucas's decision. Real run stays Kaggle shard-a-shard, gated
on Lucas, never his PC.
