# Report
Adopted: tokens/speed as central objectives, TTFT/prefill/decode dashboard, Paged KV+batching+embedding preserved.
## Real CPU measurement on this VM (operations, not model inference)
- Projection matvec 5120x5120: fp16 172,91ms vs naive int4-dequant 59,15ms (memory bandwidth; not a fused kernel nor tok/s).
- Embedding lookup 2048: direct 0,173ms vs dedup 0,190ms — dedup did NOT win here, negative recorded.
- KV prefix 2048x5120: copy 1,19ms vs shared block ~0ms — paged/prefix avoids a real copy.
- Benchmark max memory: 328MB.
## Honest
None of the numbers above is Qwen14B tokens/s. The real gate requires the full dashboard in Kaggle screening with the model, prefill/decode/TTFT separated. Prior synthetic results not promoted to real.
