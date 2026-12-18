# Decision: opt-in paged KV cache with copy-on-write fork

Date: 2026-12-18 (night12, local only, not pushed).

## Problem

Queued KV slices keep one contiguous cache per sequence (GQA
layout; optional int8). Exact, but: (a) sampling n>1 or beam
candidates copy the whole prompt-prefix KV per sequence; (b)
preallocating max_seq wastes the unused tail. Both fight the HPSI
goal of running heavy models on small local memory.

## Decision

Add `hpsi/qwen_kv_paged.py`, opt-in, imported by nothing yet,
defaults unchanged:

- Fixed block pool sized by the caller (peak KV memory bounded up
  front, composable with the night11 resident-memory planner);
  one block holds all layers for `block_size` tokens.
- `fork()` shares blocks by refcount and allocates nothing;
  divergent appends copy only the shared partial tail block
  (copy-on-write). Full shared blocks are never copied.
- Exact semantics: no eviction, no sliding window, no precision
  change; `gather(layer)` is bit-identical to a contiguous cache.
- Fail-closed: exhaustion is pre-checked (including the CoW
  block) and raises before any mutation; shape/dtype/finiteness
  validated; use-after-release and double-release raise.

## Non-goals / gates

- No wiring into the generate loop or tiled attention in this
  slice (block-wise attention consumption is a follow-up).
- No int8 paged variant yet; dtype is fp32/fp16 only.
- Synthetic evidence only; no quality/latency/7B claim.
  G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root license is
  Lucas's decision. Qwen real remains Kaggle/cloud-gated.
