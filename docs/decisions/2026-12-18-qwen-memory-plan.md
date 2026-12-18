# Qwen end-to-end memory planner (2026-12-18, night11, local only)

Gap: each queued slice bounds one buffer (embed cache, KV f32/int8,
attention tile, lm_head tile, RoPE cache, one resident layer), but
nothing sums them, so "runs on any PC" had no pre-flight check.

`hpsi/qwen_memory_plan.py`: pure integer arithmetic, no NumPy import,
opt-in, nothing imports it yet, defaults unchanged. `plan_memory`
returns a conservative co-resident breakdown (resident layer weights
BF16, KV cache, embed/RoPE cache caps, prefill activations f32,
attention score tile, lm_head tile+logits, final norm);
`require_fits(budget)` fails closed with overage and largest
component; `max_seq_for_budget` solves the largest sequence for a
RAM budget (KV is the only seq-growing term) and self-verifies.

Honest limits: named buffers only — excludes interpreter/allocator
overhead, OS page cache for mmap'd weights and fragmentation, so
callers must leave headroom. Synthetic arithmetic at real
Qwen2.5-7B geometry; no weights downloaded (downloaded_bytes=0),
no quality/latency claim, Qwen NOT running, FINAL_GO BLOCKED,
root license untouched (Lucas's decision).

Evidence: `benchmarks/results/qwen_memory_plan_20261218.json` —
peak 0.7462 GiB @ seq 8192 int8 KV (1.3957 GiB f32), 1.423 GiB
@ 32768 int8; max seq in 2 GiB: 53,721 int8 vs 13,850 f32.
Cross-checked: layer bytes == adapter `layer_bytes_bf16`, int8 KV
== queued `quantized_kv_bytes`.
