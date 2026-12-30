# Feature 033 — cheap moments (einsum/streaming) + eval 2048

Origin: Feature 032 dim2 encode 2,67x (124,2 s, PPL-512 3,847
410m), moments became the bottleneck (182,1 s cal512, 59% of the
pipeline). cal256 sampling failed (PPL 4,233). D-15 G0 NOT
approved: eval of 512 tokens of repeated text (~196 unique tokens
x3), CPU/numpy, expensive moments.

## Scope

- Moments without sampling: full cal512 calibration forward
  with matmuls via `np.einsum(optimize=False)` (numpy
  SIMD loops) instead of the system reference BLAS, weights
  streamed per linear (mmap/fp16 shard -> transposed fp32 per
  linear, discarded), without LM head. Same math; only the fp32
  reduction order changes (difference measured vs the 032 path).
- Declared negative: quantized forward in a numpy dtype
  (fp16/int8) measured at a real shape — expected slow without quantized
  BLAS; record GFLOPS, do not adopt if it loses.
- Re-encode dim2 410m with einsum moments (032 protocol
  unchanged) + PPL-512 on the old eval via the kernel: confirm
  no regression vs 3,847.
- cal512 moments also on the 1.4b (streaming per shard), time
  vs the historical 788,6 s (031).
- Larger eval: new text authored for this feature (declared,
  no repetition, disjoint from the old CAL/EVAL), 2048 tokens,
  forward in chunks with KV cache (streaming, logits not
  materialized whole), attention/head via einsum, linears
  via the untouched kernel (dim2) / int_kernel (INT4). PPL-2048 and
  512 prefix, dim2 vs INT4 + dense FP32 baseline on the 410m
  (032/030 artifacts). 1.4b eval deferred in this round (CPU cost
  on the shared VM: the 410m pair took ~47 min of wall time);
  1.4b moments measured and eval resumable from the partial. No
  re-encode for the eval.
- No cost, nothing deleted, no push/PR/merge/release/
  visibility/force-push. Models/artifacts outside Git.
  Short local commit.

## Requirements

- FR-001: einsum moments check against the 032 path in a synthetic
  test and on real cal128 (small relative diff, declared).
- FR-002: chunked forward checks against the full forward in a
  synthetic test (equal NLL within fp32 tolerance).
- FR-003: eval text >=2048 tokens via the real tokenizer, no
  repeated paragraph, shingles disjoint from the old CAL/EVAL;
  hash recorded.
- FR-004: times/PPL/RSS/loadavg in
  `benchmarks/results/feature033.{json,md}`, limits declared
  (shared VM, CPU/numpy, one eval text).
- FR-005: synthetic smoke without a real model.

## Acceptance criteria

- AC-001: 410m cal512 moments substantially faster
  than 182,1 s (target >=2x) with re-encoded PPL-512 showing no regression
  beyond +0,02 vs 3,847 — or an honest result.
- AC-002: PPL-2048 dim2 vs INT4 (+dense) measured on the 410m;
  1.4b deferred, declared. G0 remains NOT approved (one authored
  text, CPU/numpy, slow decode remain open).
