# HPSI Unified Inference Engine + integrated benchmark (proposal, 2026-12-26)

Status: proposal to be measured. No gain claimed without measurement on real weights.
Frozen candidate: ADVANCE, ΔPPL 0,167% (1 window, 2048 tokens), baseline PPL 3,2089 — subset, not the full gate. Gate: compression ≥3,50× (design 3,55×) + ΔPPL ≤+5%.

## Idea
Integrate compression, token efficiency, and speed into a single architecture, without rewriting: on-demand tile decoder (dequantize only the tile and execute, without materializing dense), paged + adaptive INT8 KV, real continuous batching, streamed embedding/LM-head, optional prefix/context, speculative decoding last. Existing modules (qwen_kv_paged, qwen_cont_batch, qwen_embed, qwen_generate, qwen_memory_plan) have synthetic/partial evidence — theoretical gains do not add up.

Priority: P0 direct execution of compressed weights + integrated benchmark; P1 paged/adaptive KV and real batching; P2 prefix cache and speculative.

## Integrated benchmark A–D (same configuration, prompts, limits, hardware)
A BF16/FP16 baseline · B current HPSI/FP16 · C HPSI/adaptive INT8 KV · D C + paged/batching.
Measure in all of them: PPL and per-window degradation (≤5%), compression, input/output/useful tokens per task, TTFT, prefill and decode tok/s, latency, peak RAM/VRAM, decompression/movement time. Useful efficiency = correct tasks/(tokens×time).
Quota: small screening → optimization only with a concrete bottleneck → frozen final validation. No GPU for a feature without a CPU test/numerical equivalence.
