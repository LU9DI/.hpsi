# Feature 005 — Lookup acceleration for the additive codebook kernel

Status: Implemented (Python/NumPy CPU reference; see converge.md)

## Why this feature, and why now

Feature 004 measured exact partial-product lookup on the VQ dim 4 kernel
(median 890.22 → 227.87 ms, 3.91×, bit-identical output) and named
"additive-variant lookup (same table trick per stage)" as an open
follow-up; it was explicitly out of scope there. The additive variants
from Feature 003 (2 stages dim 8 at 2.004 bits/weight, held-out rel L2
0.3277; 4 stages at 4.009 bits/weight, rel L2 0.1138 vs INT4 0.1010)
still run through the slab kernel (`additive_kernel`). This feature
evaluates the same kernel change on both additive variants: same
representations, same artifacts, same protocol — only the kernel
changes. It does not depend on the D-15 canonical fixture (G0
untouched) or on any unrecovered document.

## User story

As an HPSI developer, I can execute `Y = X Wᵀ` from the Feature 003
additive representations (2 and 4 stages, dim 8, K=256) through a
lookup kernel that precomputes, per input group and per stage, the
partial product of every stage codebook center with the input group,
and gathers each output row's per-stage contribution by code — and I
can compare its latency, allocation and output against the slab kernel
measured in the same run, so the speedup (or lack of it) per stage
count is a measured fact.

## Scope

In scope:

1. `additive_lookup_kernel` in `hpsi/codec.py` (production): generic
   over stage count, subvector dim and K.
2. Benchmark `benchmarks/feature005.py`: Feature 003/004 protocol
   (4096×4096, seed 20261208, held-out batch 64, warmup + 7 trials)
   measuring slab kernel (before) and lookup kernel (after) interleaved
   in the same run for additive-2 and additive-4, plus secondary batch
   sensitivity (batch 1/8/64).
3. Tests in `tests/test_feature005.py`.

Out of scope: per-group scales, jointly trained additive quantization,
GPU kernels, real-model quality claims, format changes (artifacts are
byte-identical in size to Feature 003's additive artifacts), the D-15
fixture (G0 untouched).

## Functional requirements

- FR-001: Per input group `g` and stage `s`, the kernel builds only
  the partial-product table `T_s = centers_s @ x_g.T` of shape
  `K × batch` (fp32) and accumulates `yt += T_s[codes[s, :, g]]` into
  an `m × batch` fp32 accumulator, returned as `batch × m`. No
  `m × n` allocation, no decoded weight slab, no dense `W` (dense
  counter stays 0). One table exists at a time; tables are not
  retained across groups or stages.
- FR-002: The codes transpose (`stages × n/dim × m` uint8, same byte
  count as the codes) is built inside the kernel so its cost is inside
  the measured latency; no precomputation is hidden outside the timing.
  *Amended 2026-12-11 (transposed-layout follow-up; origin: converge
  004/005 disclosure + `docs/ideas-inventory-2026-12-11.md`):* as in
  Feature 004 FR-002 amended — transpose paid once at representation
  construction, outside kernel timing/peak, disclosed in benchmark
  notes; artifact bytes/format unchanged; in-artifact transposed
  layout remains a format/descriptor decision (spec 007).
- FR-003: Output matches the slab kernel and the test-only decoded
  reference within fp32 tolerance; held-out error vs the FP16
  reference is therefore the Feature 003 additive error, re-measured
  in-run for both stage counts.
- FR-004: Instrumentation records per kernel and variant: latency
  (median/p95/min, interleaved trials), dense bytes materialized (0),
  max slab bytes (slab kernel) / max lookup table bytes (lookup
  kernel), tracemalloc peak incremental allocation, groups processed.
- FR-005: Benchmark records environment, seeds, sizes, artifact bytes
  (actual `.hpsi` container size, as in Feature 003), encode time and
  the before/after verdict per variant from measured medians only. No
  speedup claim beyond the run.

## Acceptance criteria

- AC-001: Lookup output matches slab kernel output (max abs diff at
  fp32 rounding scale) and held-out error equals the slab kernel's,
  for both additive-2 and additive-4.
- AC-002: Lookup median latency at 4096×4096, batch 64 is lower than
  the slab kernel's in the same interleaved run for each variant — or
  the negative result is reported with the numbers, unvarnished.
- AC-003: No dense materialization; max lookup table is `K × batch`
  fp32; allocation peak below the dense FP16 tensor size, with the
  codes-transpose contribution (stages × codes bytes) disclosed in the
  measured peak rather than hidden. *(Amended 2026-12-11: with the
  transposed in-memory layout the peak excludes the transpose, paid at
  construction; see FR-002 amendment.)*
- AC-004: Existing tests keep passing; new tests cover lookup vs slab
  / decoded reference (2 and 4 stages, batch 1), allocation ceiling
  and benchmark smoke.

## Clarifications (resolved)

- "Lookup" is the Feature 004 exact partial-product lookup applied per
  stage: each stage table depends on the runtime input group, so it is
  rebuilt per group per call; it is not a cache of calibration answers
  and cannot memorize inputs. Held-out inputs are used for error, as
  before.
- The arithmetic trade scales with stages: the slab kernel decodes one
  summed `m × dim` slab per group (stages gathers of `m × dim`) and
  multiplies `batch × dim @ dim × m`; lookup multiplies
  `K × dim @ dim × batch` per stage and gathers/adds `m × batch` per
  stage. Whether lookup still wins at 4 stages — where gather-adds
  double relative to additive-2 while the saved matmul stays the same
  — is measured, not assumed.
- Stage tables cannot be merged into one table before the gather:
  each output row selects a different code per stage, so the per-stage
  gathers are inherent to this representation.
- Batch sensitivity is reported because the table is `K × batch`, as
  in Feature 004.
