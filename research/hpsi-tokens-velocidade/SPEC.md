# HPSI — tokens and speed as central objectives
Three inseparable objectives: representation cost, cost per token, unnecessary tokens/operations per task.
## Preserve (already in the repo, declared maturity)
- Qwen Paged KV (`hpsi/qwen_kv_paged.py`): shared KV blocks, opt-in, no real gain proven.
- Continuous batching (`hpsi/qwen_cont_batch.py`): prioritized decode, limited prefill, experimental/synthetic.
- Streamed Embedding (`hpsi/qwen_embed.py`): on-demand rows, dedup, LRU cache, synthetic evidence.
- Prefix cache, speculative, beam, latent KV, memory plan: same, do not discard.
## Five fronts
A token efficiency (reused prefix/context, tokenizer intact); B decode (verified speculative, fused kernels, KV/attention); C prefill (chunked, prefix cache, incremental encode); D concurrency (batching, paged KV, adaptive scheduler); E computation (operate on compressed data, adaptive precision, prefetch, RAM/SSD/GPU).
## Mandatory dashboard (painel.py)
PPL/quality, TTFT, prefill tok/s, decode tok/s, useful tokens/task, total latency, max memory, energy/token, compression. Separate CPU/GPU/distributed. Synthetic never becomes a real claim.
## Progression
14B quality+real encode/decode; 30-34B cache/prefill/batching; 70B blocks/KV/throughput; 100-400B distribution; 1-1,2T MoE on demand. Optimization follows each stage; it does not wait for 70B.
