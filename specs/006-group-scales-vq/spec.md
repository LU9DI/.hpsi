# Feature 006 — Per-group scales on VQ dim 4

Status: Implemented (Python/NumPy CPU reference; see converge.md)

## Why this feature, and why now

Feature 003 measured VQ dim 4 (K=256) as the best ≈2 bits/weight
variant (held-out rel L2 0.3152 at 2.002 bits/weight vs INT2 0.3843 at
2.126), and Feature 004/005 converge reports both named "per-group
scales on VQ dim 4" as an open follow-up. INT2's rate includes fp16
scales per (row, 128-column group); VQ dim 4 currently has no scales at
all, so part of its rate advantage is unspent. This feature spends that
rate the same way INT does — one fp16 scale per (row, group of 128
input columns), +0.125 bits/weight, landing at approximately INT2's
rate — and measures whether the error reduction is worth the bytes and
the kernel cost. It does not depend on the D-15 canonical fixture (G0
untouched), on any real tensor, or on any unrecovered document.

## User story

As an HPSI developer, I can encode the Feature 003 matrix as VQ dim 4
with per-group scales, execute `Y = X Wᵀ` from the scaled
representation through a lookup kernel without materializing dense
`W`, and compare held-out error, artifact size and latency against the
unscaled VQ dim 4 and INT2 re-measured in the same run — so whether
scales pay for their rate on this workload is a measured fact, not an
assumption imported from scalar quantization.

## Scope

In scope:

1. `ScaledCodebookRepresentation`, `fit_group_scales`,
   `normalize_groups`, `scaled_codebook_lookup_kernel` and a test-only
   `decode_scaled_reference` in `hpsi/codec.py` (production).
2. Two scaled variants at group=128, dim=4, K=256:
   - **post-hoc**: identical codes/codebook to unscaled VQ dim 4;
     scales fitted afterwards by per-group least squares.
   - **normalized**: codebook trained and codes assigned on the
     per-group RMS-normalized matrix, then scales fitted by least
     squares against the original matrix.
3. Benchmark `benchmarks/feature006.py`: Feature 003/004/005 protocol
   (4096×4096, seed 20261208, held-out batch 64, warmup + 7
   interleaved trials) measuring unscaled lookup, both scaled
   variants and INT2 in the same run, plus post-hoc group-size
   sensitivity (group 256 and 512: error and artifact bytes).
4. Tests in `tests/test_feature006.py`.

Out of scope: quantized/compressed scales, per-subvector scales,
additive-variant scales, jointly trained additive quantization, GPU
kernels, real-tensor or real-model quality claims, format changes
beyond storing the scales tensor in the existing container, the D-15
fixture (G0 untouched).

## Functional requirements

- FR-001: A scale is one fp16 value per (row, group of `group`
  consecutive input columns); `group` must be a multiple of the
  subvector `dim` and divide `n`. The decoded weight is
  `scale[row, col // group] * center[codes[row, col // dim]]`.
  Scales bytes are part of the artifact and of bits/weight.
- FR-002: `fit_group_scales` computes the least-squares optimal scale
  per group, `s = <w, ŵ> / <ŵ, ŵ>` over the group's weights (ŵ = the
  unscaled decode), in row chunks without materializing dense ŵ;
  a zero denominator yields the neutral scale 1.0. Stored scales are
  fp16; the kernel upcasts to fp32. Because s=1 is feasible, fitted
  scales never increase per-group weight MSE before fp16 rounding.
- FR-003: `normalize_groups` divides each (row, group) by its RMS
  (zero groups stay zero), so the normalized variant's codebook is
  trained on magnitude-equalized subvectors; its scales are then
  fitted by FR-002 against the original matrix, not assumed equal to
  the RMS values.
- FR-004: `scaled_codebook_lookup_kernel` is the Feature 004 lookup
  kernel with grouped accumulation: within one scale group it sums the
  `group/dim` per-subvector gather contributions into an `m × batch`
  fp32 buffer, then applies the per-row scale once
  (`yt += buffer * scale[:, None]`, distributivity), instead of
  multiplying every subvector gather. No `m × n` allocation, no
  decoded slab, dense counter stays 0; the codes transpose is built
  inside the kernel so its cost is timed, as in Feature 004.
  *(Amended 2026-12-11: transposed in-memory layout, transpose paid at
  representation construction and disclosed outside kernel timing, as
  in Feature 004 FR-002 amended; artifact bytes/format unchanged.)*
- FR-005: Instrumentation and benchmark reporting follow Feature
  004/005: latency (median/p95/min, interleaved, alternating order),
  held-out error vs FP16 reference, artifact bytes from the actual
  `.hpsi` container (codes + codebook + scales), effective
  bits/weight, encode time, dense bytes (0), max lookup table bytes,
  tracemalloc peak. INT2 is re-measured in-run; acceptance is judged
  against same-run numbers only.

## Acceptance criteria

- AC-001: At group=128, at least one scaled variant's held-out rel L2
  is lower than unscaled VQ dim 4's in the same run, with the extra
  rate (artifact bytes / bits-per-weight delta) disclosed — or the
  negative result is reported with the numbers, unvarnished. The
  size of the gain relative to the rate spent is part of the verdict,
  not just its sign.
- AC-002: Scaled variants vs same-run INT2: held-out error and
  effective bits/weight both reported; the scaled artifact is
  expected to land within ±0.01 bits/weight of INT2 (same scale cost,
  plus the codebook), and any rate excess over INT2 is stated, not
  rounded away.
- AC-003: Scaled lookup median latency at 4096×4096, batch 64 is at
  most 1.25× the unscaled lookup median in the same interleaved run
  (grouped accumulation should make scales near-free; a per-subvector
  multiply was prototyped at ≈1.75× and rejected) — or the overhead
  is reported as measured.
- AC-004: No dense materialization; max lookup table is `K × batch`
  fp32; allocation peak below the dense FP16 tensor size.
- AC-005: Existing tests keep passing; new tests cover scaled kernel
  vs decoded reference (post-hoc and normalized, batch 1), scale
  fitting never increasing weight MSE, zero-group handling,
  allocation ceiling and benchmark smoke. Group-size sensitivity
  (256/512) is reported in the benchmark artifact.

## Clarifications (resolved)

- "Per-group" means per (output row, input-column group), exactly the
  INT baseline's grouping (`INT_GROUP=128`), so the scale rate cost is
  directly comparable. Per-subvector scales (one per code) would cost
  more than the codes themselves and are out of scope.
- On i.i.d. Gaussian weights, per-group magnitude variation is small
  (local RMS over 128 samples varies by ≈6%), so a small gain is the
  honest expectation; scales are expected to matter more on tensors
  with real magnitude structure, which this feature does not measure
  and must not claim. A small or negative rate–distortion verdict on
  synthetic weights is a valid, reportable outcome.
- Post-hoc vs normalized isolates where any gain comes from: fitting
  scales to a fixed representation vs letting the codebook specialize
  on normalized subvectors. Both variants have identical artifact
  size; only encode differs.
- Grouped accumulation changes fp32 rounding order vs per-subvector
  scaling; output agreement is judged at fp32 rounding scale against
  the decoded reference, as in Feature 005.
