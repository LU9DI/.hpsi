# Feature 002 — Baseline encoded matrix operator

Status: Implemented (Python/NumPy CPU reference; see plan.md deviations)

## User story

As an HPSI developer, I can encode a deterministic 4096×4096 matrix as FP16,
INT4, INT2 and a codebook representation, execute `Y = X Wᵀ` on CPU from each
representation, and compare artifact size, held-out output error and latency —
so that later lookup/GPU work is judged against honest baselines.

## Scope

In scope: deterministic synthetic matrix and input splits, FP16 reference,
groupwise symmetric INT4/INT2 baselines, vector-quantized codebook
representation with a direct-compute CPU kernel, allocation instrumentation,
reproducible benchmark artifact. Out of scope: lookup tables (Feature 003),
GPU kernels, MoE, model conversion, quality claims on real models.

## Functional requirements

- FR-001: Matrix `W` (4096×4096 default) is generated from a fixed seed as
  Gaussian entries scaled by `1/sqrt(n)`; generation parameters are recorded
  in the benchmark artifact. Smaller sizes are allowed for tests and must be
  labelled as reduced.
- FR-002: Input splits are disjoint by construction (distinct seeds):
  calibration, validation and held-out test. Headline error is held-out only.
  The codebook is fit on weight subvectors (encoder-side data), never on
  held-out inputs.
- FR-003: FP16 baseline stores `W` as IEEE fp16 and accumulates in fp32.
- FR-004: INT4/INT2 baselines use symmetric per-row-group scales (group 128
  along `n`, fp16 scales), MSE-optimal scale search per group, round-to-nearest, saturation to the signed range,
  bit-packed codes. Scales count toward artifact size.
- FR-005: Codebook representation partitions each row into subvectors of
  dimension 8 along `n`, one uint8 code per subvector (K=256), codebook
  stored fp16. Training is deterministic seeded k-means (Lloyd) on a seeded
  sample of weight subvectors with deterministic empty-cluster reseeding.
- FR-006: The codebook kernel consumes codes + codebook directly, group by
  group. It must not materialize the complete dense `W` (any dtype) or a
  complete decoded copy; the largest decoded slab is one input-group slab
  (`m × 8` fp32). Accumulation is fp32.
- FR-007: Every representation is stored in a Feature 001 `.hpsi` container
  (raw tensors); reported artifact size is the actual container file size,
  including header, directories and padding.
- FR-008: Instrumentation records, per representation: artifact bytes,
  encode time, kernel latency (warmup + repeated trials, median/p95),
  held-out relative L2 error, cosine similarity and max abs error vs the
  FP16 reference output, and peak incremental Python allocation during the
  kernel (tracemalloc) plus explicit dense-materialization counters.
- FR-009: No speedup or compression claim is made beyond the measured
  numbers in the benchmark artifact; environment (versions, platform, CPU
  count, seeds, sizes, batch) is recorded with the results.

## Acceptance criteria

- AC-001: Determinism: same seed/config produces identical codes, codebook
  and container bytes across runs.
- AC-002: Codebook kernel output matches a test-only decoded reference
  within fp32 tolerance on a small matrix; INT packing round-trips within
  quantization bounds.
- AC-003: Kernel allocation peak on the benchmark size is far below the
  dense FP16 tensor size and the dense-materialization counter is zero.
- AC-004: Benchmark runs end-to-end at 4096×4096 and writes JSON + Markdown
  results with all FR-008 fields for FP16, INT4, INT2 and codebook.
- AC-005: Held-out inputs are never used for fitting or selection; split
  seeds are distinct and recorded.

## Clarifications (resolved)

- Synthetic Gaussian weights are a correctness/measurement vehicle, not a
  proxy for real model quality; no perplexity claim is made.
- Batch size 64 for latency/error; latency is warm-cache, single process,
  NumPy BLAS for dense paths. CPU-vs-CPU only.
- Codebook subvector dimension 8 / K=256 = 1 bit/weight nominal; actual
  bits/weight is computed from measured artifact bytes.
- INT baselines may dequantize row-chunks (they are baselines, not the HPSI
  path); chunk size is recorded.
