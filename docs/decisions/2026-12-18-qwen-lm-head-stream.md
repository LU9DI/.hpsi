# Streamed lm_head + fused sampler (2026-12-18, local slice, no GO)

## Bottleneck

After the Qwen adapter (#167), sharded store (#168), gate/up fusion
(#169) and shard-a-shard encode (#170), nothing on the Qwen path
computes final logits. The only logits path in the repo is the
Pythia experimental pipeline, which widens the whole head to fp32
and materializes the full `[vocab]` logits vector. On Qwen2.5-7B
geometry the lm_head is 152064 x 3584 = 545M parameters
(1,089,994,752 bytes in bf16) — the largest single tensor, read in
full per generated token — so a dense head/logits breaks the
bounded-residency, dense=0 contract.

Dedupe checked live 2026-12-18: main `88c0eef` (#170), open PRs
#171/#137/#121; activation-weighted calibration already exists
(`codec.train_codebook_weighted`, feature 009), KV quantization
exists as benchmark features 071–077, RoPE/GQA live in the adapter,
and the queued local slices (row-tile mmap reads, multi-layer
stream, GQA KV cache/decode, shard codebook calibration, container
assembly) do not cover lm_head/sampling. No sampler existed in
`hpsi/`.

## Slice

`hpsi/qwen_lm_head.py` (opt-in, default paths unchanged):

- `greedy_streamed` / `topk_streamed`: exact argmax/top-k over
  vocab-row tiles from a caller provider; bounded candidate set,
  `dense_head_bytes_materialized=0`,
  `full_logits_bytes_materialized=0`, peak tile/logits reported.
- `sample_streamed`: exact temperature draw in two streamed passes
  (online log-sum-exp + inverse CDF); exact within top-k when
  capped; top-p nucleus over retained candidates, failing closed
  when the cap cannot cover the requested mass.
- Sparse `logit_bias`/`banned` applied per tile (no dense bias).
- `final_norm_greedy`: RMSNorm + streamed greedy at `QwenConfig`
  geometry.
- Fail-closed on shape/dtype/non-finite/provider row-count errors,
  out-of-range sparse ids, bad k/temperature/top_p, unseeded
  sampling, and provider tiles mutating between sampling passes.
  Ties break to the lower token id, matching dense `argmax`.

## Evidence (synthetic, downloaded_bytes=0)

- `tests/test_qwen_lm_head.py`: 11 tests vs dense oracle on reduced
  geometry (tile sizes 1..vocab+5, ties, bias/banned, fp16 tiles,
  full-distribution CDF replay for 20 seeds, top-k/top-p, fail-closed
  matrix, provider mutation). With adapter+gateup suites: 25 tests OK.
- `benchmarks/qwen_lm_head_stream.py` →
  `benchmarks/results/qwen_lm_head_stream_20261218.json`: real
  geometry 152064x3584, tiles generated on the fly, verdict PASSOU —
  peak logits 4,096 B vs 608,256 B dense (148.5x), peak tile
  7,340,032 B, 149 tiles, greedy/top-32 invariant across tile sizes,
  dense head/logits materialized = 0. Elapsed time includes synthetic
  tile generation and is not a latency claim.

## Not claimed / gates

No real weights downloaded or run; 7B quality/PPL/latency/RSS
unmeasured. Real run stays Kaggle/cloud-only, separately gated,
never the owner's PC. G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED,
root license remains the owner decision. No GO.

## Publication manifest (future, not published)

Base: `main` @ `88c0eef`. New files only, no existing file touched:

- `hpsi/qwen_lm_head.py`
- `tests/test_qwen_lm_head.py`
- `benchmarks/qwen_lm_head_stream.py`
- `benchmarks/results/qwen_lm_head_stream_20261218.json`
- `docs/decisions/2026-12-18-qwen-lm-head-stream.md`

Suggested branch: `feat/qwen-lm-head-stream-20261218`. Dedupe
against the queued local slices before pushing (none overlaps as of
2026-12-18). Next bottleneck after this: embed lookup + lm_head
over coded (compressed) tiles instead of raw fp16/fp32 provider
tiles, and wiring final-norm/lm_head into the queued multi-layer
stream + KV-cache decode loop for an end-to-end token step.
