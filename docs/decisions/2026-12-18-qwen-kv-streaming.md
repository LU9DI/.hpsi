# Decision: bounded streaming KV window (sink + recent window), opt-in

Date: 2026-12-18 (night16, local staging, not pushed)

## Problem

Queued KV slices bound representation (contiguous GQA, int8 codes,
paged CoW blocks) and tiled attention bounds score tiles, but cache
retention still grows one token per generated token without limit.
On a small local machine running a streamed heavy model, unbounded
KV growth is what exhausts RAM on long generations.

## Decision

Add `hpsi/qwen_kv_streaming.py`: `StreamingKVWindow`, opt-in
(`enabled=True` required, construction otherwise raises), fail-closed
validation of the whole append block before any mutation. The first
`sink_tokens` positions are pinned; the most recent `window_tokens`
positions after them live in a preallocated ring buffer. Resident
bytes are fixed at construction. Retained values are bit-exact
float32 copies; `positions()` exposes original positions and
`cache_positions()` the contiguous re-indexing, leaving the RoPE
choice to the caller. Nothing imports it yet; defaults unchanged.

## Non-claims / gates

Eviction is lossy versus full-context attention: no quality claim.
No latency/throughput/7B claim; evidence is synthetic with
`downloaded_bytes=0` and dense full-context KV materialized = 0.
Wiring into the generate loop / paged KV / tiled attention, choosing
sink/window sizes, and any real-model quality measurement are
separate gated slices (Qwen real only Kaggle/cloud, Lucas's gate).
G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root license = Lucas.
