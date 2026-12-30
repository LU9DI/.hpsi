# Exact prefix cache across requests (night20, opt-in)

## Problem
The queued Qwen path shares a prefix within a request
(paged KV CoW, night12) and schedules many requests (continuous
batching, night15), but nothing reuses KV already computed by a
previous request. On a local PC, the dominant repeated cost is
re-prefilling the same system prompt/few-shot on every request. Prefill
is the expensive phase (all tokens through all layers); skipping a
cached prefix is a direct latency/energy saving at identical quality —
the same tokens at the same positions produce the same K/V under causal
attention.

## Decision
A content-addressed index over the caller's KV blocks (paged KV ids;
this module never stores KV bytes):

- fixed blocks, only full blocks are cacheable;
- chained key (parent key + block tokens): the same tokens under
  a different context do not hit;
- the hash is only an index — a hit requires exact token and parent equality, so
  a collision degrades to a miss, never wrong KV;
- `lookup` returns the largest aligned prefix and pins (pin/refcount) the
  blocks; LRU eviction only of unpinned blocks — live KV is never freed;
- a hard byte budget (`bytes_per_block` from the caller; Qwen2.5-7B fp16
  geometry = 57.344 B/token, arithmetic only);
- an insert that does not fit whole records the prefix that fits and reports
  `skipped_blocks` (a budget smaller than the prompt still caches the
  head, measured in the benchmark).

## Declared limits
- Exact reuse only if the caller's KV depends solely on (tokens,
  positions). Per-request transforms (different RoPE scaling,
  KV quantization with local scales, a sliding window that has already dropped
  positions) require separate instances per namespace.
- A final partial block is never cached: up to `block_size-1` tokens of
  shared prefix are recomputed.
- No quality/latency/7B claim: synthetic evidence,
  downloaded_bytes=0, real Qwen remains Kaggle/cloud, FINAL_GO BLOCKED.
