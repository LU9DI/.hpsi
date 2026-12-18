# Streamed Qwen token embedding (2026-12-18, local slice, no GO)

## Bottleneck

After the Qwen adapter (#167), sharded store (#168), gate/up fusion
(#169), shard-a-shard encode (#170) and the queued local slices
(evidence manifest, tile-read, encode checkpoint #171, multi-layer
stream, GQA KV, shard calibration, container assembly, lm_head
stream), nothing on the Qwen path embeds token ids: the adapter
starts from hidden states. On Qwen2.5-7B geometry
`model.embed_tokens.weight` is 152064 x 3584 = 545M parameters
(1,089,994,752 bytes in bf16), yet a step only touches its own token
rows, so a dense embedding materialization breaks the
bounded-residency, dense=0 contract before layer 0 even runs.

Dedupe checked live 2026-12-18: main `88c0eef` (#170), open PRs
#171 (encode checkpoint), #137, #121. No embedding lookup existed in
`hpsi/` (only a synthetic fixture tensor in the adapter test).

## Slice

`hpsi/qwen_embed.py` (opt-in, default paths unchanged, NumPy only):

- `StreamedEmbedding(provider, vocab_size, hidden_size, cache_bytes,
  chunk_rows, max_fetch_rows)`: provider returns rows for a tuple of
  ids (mmap shard / compressed container / synthetic). Repeated ids
  are deduped per position chunk; misses are fetched sorted, in
  bounded batches; an LRU float32 row cache under a hard byte budget
  persists across chunks/steps. Only dense allocation is the
  `[seq, hidden]` output; `dense_embed_bytes_materialized=0`.
- Rows are copied on fetch (provider buffer mutation cannot poison
  the cache); cached rows are read-only. Eviction runs after the
  chunk is filled, so it cannot drop a hit still needed in-chunk.
- Fail-closed: empty/non-int/bool/out-of-vocab ids, bad geometry or
  budgets, provider shape/dtype/non-finite errors. A row larger than
  the cache budget is served, counted (`rows_not_cached`), never
  cached over budget. Cache thrash under a too-small budget is
  disclosed via `rows_fetched`, not hidden.
- `embed_tokens(...)` one-shot wrapper; `embedding_bytes(cfg)`.

## Evidence (synthetic, downloaded_bytes=0)

- `tests/test_qwen_embed.py`: 10 tests vs dense oracle (repeats,
  chunking, dedupe, LRU budget/refetch, in-chunk eviction, oversize
  row, provider mutation, fp16 widening, fail-closed matrix,
  evidence gate). With adapter+gateup+lm_head suites: 35 tests OK.
- `benchmarks/qwen_embed_stream.py` →
  `benchmarks/results/qwen_embed_stream_20261218.json`: real geometry
  152064x3584, seq 8192 over 1024 unique ids, rows generated on the
  fly, verdict PASSOU — cold fetched exactly 1024 rows in 20 provider
  calls, warm fetched 0 (8192 cache hits), peak cache 14,680,064 B
  within the 16 MiB budget, exact vs per-row oracle, dense embedding
  materialized = 0. Elapsed includes synthetic row generation and is
  not a latency claim. Note the `[8192, 3584]` float32 output itself
  is 117,440,512 B; chunked prefill remains the caller's lever.

## Not claimed / gates

No real weights downloaded or run; 7B quality/PPL/latency/RSS
unmeasured; provider wiring to the sharded store / compressed
container not in slice; root license is the owner's decision.
G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED. No GO.
