# Feature 003 — Rate–distortion at equivalent bits/weight

Status: Implemented (Python/NumPy CPU reference; see plan.md deviations)

## Why this feature, and why now

Feature 002 compared quality at unequal rates: the codebook used
1.002 bits/weight (dim 8, K=256) against INT2 at 2.126 and INT4 at 4.126
bits/weight. Its worse held-out error (0.5703 vs 0.3843 / 0.1010) therefore
does not decide whether codebook representations compete at equal rate.
Lookup acceleration (the README's original Feature 003) speeds up a kernel
but does not fix distortion, so rate–distortion is measured first; lookup is
deferred, not cancelled.

## User story

As an HPSI developer, I can encode the same deterministic 4096×4096 matrix
with codebook variants at ≈2 and ≈4 bits/weight, execute `Y = X Wᵀ` from
each variant without materializing dense `W`, and compare held-out error,
artifact size and latency against INT2/INT4 re-measured in the same run —
so the codec direction is judged at equivalent rate.

## Scope

In scope, all direct-compute with no dense `W` on the kernel path:

1. **VQ dim 4, K=256** — one uint8 code per 4 weights, nominal 2 bits/weight.
2. **Additive/residual VQ, 2 stages of dim 8, K=256** — stage 2 codebook
   trained on the residual of stage 1; nominal 2 bits/weight.
3. **Additive/residual VQ, 4 stages of dim 8, K=256** — nominal 4 bits/weight.

Baselines FP16, INT2 and INT4 are re-measured in the same run, same matrix,
same splits, same protocol as Feature 002. Out of scope: lookup tables, GPU
kernels, per-group scales on codebook variants (only if 1–3 justify it, as a
follow-up), real-model quality claims, MoE, model conversion.

## Functional requirements

- FR-001: Same deterministic matrix (4096×4096 default, seed 20261208,
  Gaussian/`sqrt(n)`) and same disjoint calibration/validation/held-out
  input splits (seeds 101/202/303, batch 64) as Feature 002. Headline error
  is held-out only; codebooks are fit on weight subvectors/residuals
  (encoder-side data), never on held-out inputs.
- FR-002: VQ dim 4 uses the Feature 002 deterministic seeded k-means and
  encoder with subvector dimension 4, K=256, fp16 codebook.
- FR-003: Additive codebooks are trained greedily by stage: stage `s`
  codebook is deterministic seeded k-means (seed `404 + s`) on the residual
  left by stages `< s` under greedy encoding with the stored fp16 centers.
- FR-004: Additive encoding is greedy stage-by-stage followed by a declared
  number of deterministic coordinate-refinement passes (default 2): each
  stage's code is re-chosen as the nearest center to the residual left by
  the other stages. Refinement never increases per-subvector squared error.
  Codes are uint8 per stage; codebooks are fp16 `(stages, K, dim)`.
- FR-005: The additive kernel consumes codes + codebooks directly, group by
  group: for input group `g` it builds only the `m × dim` fp32 slab
  `Σ_s C_s[codes[s, :, g]]` and accumulates `X[:, dim·g:dim·(g+1)] @ slab.T`.
  It must not materialize the complete dense `W` or a complete decoded
  copy. Accumulation is fp32. The VQ dim 4 kernel is the Feature 002 kernel
  with `dim=4` (slab `m × 4`).
- FR-006: Every representation (baselines and variants) is stored in a
  Feature 001 `.hpsi` container as raw tensors (codes, codebooks, packed
  INT codes, scales); reported artifact size is the actual container file
  size including header, directories and padding, and effective
  bits/weight is computed from those measured bytes.
- FR-007: Instrumentation records per representation: artifact bytes,
  effective bits/weight, encode time, kernel latency (warmup + repeated
  trials, median/p95), held-out relative L2, cosine and max abs error vs
  the FP16 reference output; for codebook variants also dense-materialization
  counter (must be 0), max decoded slab bytes and tracemalloc peak
  incremental allocation during the kernel.
- FR-008: Acceptance is judged against the INT baselines measured in the
  same run, not against Feature 002 numbers. Environment, seeds, sizes and
  codec parameters are recorded with the results. No speedup or compression
  claim beyond the measured numbers.

## Acceptance criteria

- AC-001: At ≤2.125 effective bits/weight, at least one variant beats the
  same-run INT2 held-out relative L2 — or the negative result is reported
  with the numbers, unvarnished.
- AC-002: At ≤4.125 effective bits/weight, the 4-stage additive variant
  approaches or beats the same-run INT4 held-out relative L2 — or the gap is
  reported with the numbers.
- AC-003: No variant materializes dense `W` on the kernel path: dense
  counter 0, max slab `m × dim` fp32, allocation peak far below the dense
  FP16 tensor size.
- AC-004: Determinism: same seed/config produces identical codebooks and
  codes across runs; additive kernel output matches a test-only decoded
  reference within fp32 tolerance; refinement does not increase weight MSE
  vs greedy encoding.
- AC-005: Benchmark runs end-to-end at 4096×4096 and writes JSON + Markdown
  results with all FR-007 fields for FP16, INT2, INT4, VQ dim 4, additive-2
  and additive-4.
- AC-006: Existing Feature 001/002 tests keep passing; new tests cover
  additive encode/kernel, byte counting and allocation ceiling.

## Clarifications (resolved)

- "Additive" here is residual VQ with greedy stage training (FR-003) plus
  coordinate refinement at encode time (FR-004); it is not joint additive
  quantization training (e.g. beam-search AQ codebook learning).
- Nominal bits/weight (2 or 4) excludes codebook/container overhead;
  acceptance uses effective bits/weight from measured artifact bytes, which
  must still be ≤ the INT baseline's effective rate (2.126 / 4.126 in
  Feature 002) for the comparison to count as equivalent-rate.
- Synthetic Gaussian i.i.d. weights are a worst case for compression (no
  structure to exploit) and not a proxy for real model quality. A negative
  result here motivates a small real-tensor test before abandoning the
  approach; it does not by itself prove the approach fails on real weights.
- Encoder-side dense residual copies during training/encoding are allowed
  (conversion is offline); the no-materialization constraint binds the
  kernel/inference path.
- Batch 64, warm-cache latency, single process, CPU-vs-CPU only, as in
  Feature 002.
