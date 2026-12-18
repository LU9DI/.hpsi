# Int8-quantized GQA KV cache storage (opt-in, lossy)

Date: 2026-12-18. Status: local only, NOT pushed (GitHub approvals
expired). G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root license
is Lucas's decision. No weights downloaded (downloaded_bytes=0).

## Why

Queued `GQAKVCache` is float32: 114,688 B/token across 28 layers on
Qwen2.5-7B geometry, ~15.03 GB at 131,072 context — larger than the
compressed weights, first break for "heavy model on a small PC" at
long context. Feature 072 measured int8 KV error synthetically but
shipped no cache; sampler top-p/temperature and chunked prefill
already exist in queued slices, so this was the free bottleneck.

## What

`hpsi/qwen_kv_quant.py`: `QuantizedGQAKVCache`, same append
interface/geometry, int8 codes + float32 symmetric scale per
(kv_head, token), K and V separately. 29,568 B/token all layers
(3.879x smaller; ~3.88 GB at 131,072). Chunked dequant reads refuse
spans over `max_block_positions`, so dense float32 KV is never
materialized. Fail-closed validation before any write. Opt-in;
nothing imports it yet, defaults unchanged.

## Honesty

LOSSY — not bit-exact like prior slices. Per-element error bounded
by scale/2 (tested, with float32 tolerance); synthetic relative L2
error 1.81% on Gaussian K with 1% 10x outlier channels (per-token
scale suffers outliers; per-channel/grouped scales are a follow-up
candidate). NO model-quality claim: real-KV quality is a gated
cloud/CI measurement. Qwen2.5-7B is NOT running.
