# Decision: bounded RoPE cos/sin block cache (2026-12-18, opt-in)

## Bottleneck

`hpsi.qwen_adapter.apply_rope` recomputes `inv_freq` and cos/sin on
every call. The queued KV decode path calls it twice per layer per
token (Q and K): 56 trig recomputations per generated token on
Qwen2.5-7B geometry (28 layers), each for one position. That is
repeated work scaling with depth, on the path toward running heavy
models locally with bounded memory.

Dedupe: temperature/top-p sampling already exists in the queued
lm_head slice (night5); MoE is explicitly out of scope in
`specs/001`–`003`; no RoPE cache exists in the tree. This slice is
new.

## Slice

`hpsi/qwen_rope_cache.py` (new file only, NumPy-only, extractable
onto main independently): `RopeCache` holds cos/sin half-tables in
256-position blocks under a hard byte budget (default 1 MiB) with
LRU eviction. `apply` is bit-exact vs `apply_rope` (identical
float32 construction and rotate-half arithmetic), so opting in
cannot change model output. Fail-closed validation runs before any
cache mutation. Nothing imports it yet; defaults unchanged; wiring
into KV/generate is a separate slice.

## Evidence (synthetic)

`benchmarks/qwen_rope_cache.py`: 512 decode steps x 56 calls =
28,672 apply calls, max_abs_err vs `apply_rope` = 0.0 (bit-exact),
trig rows computed 512 vs 28,672 uncached (56.0x fewer), resident
262,144 B of 1,048,576 B budget, dense table materialized 0,
downloaded_bytes=0, verdict PASSOU.

## Non-claims

Synthetic counts only; no wall-clock latency claim; Qwen2.5-7B NOT
running (real run cloud/CI-only, gated by Lucas, never his PC);
FINAL_GO BLOCKED; G9 PASS_WITH_RESTRICTIONS unchanged; root
license remains Lucas's decision.
