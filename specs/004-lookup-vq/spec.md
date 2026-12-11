# Feature 004 — Lookup acceleration for the VQ dim 4 kernel

Status: Implemented (Python/NumPy CPU reference; see converge.md)

## Why this feature, and why now

Feature 003 measured VQ dim 4 (K=256, nominal 2 bits/weight, 2.002
effective) as the quality-competitive codebook variant: held-out relative
L2 0.3152 vs same-run INT2 0.3843, kernel median 905.85 ms at 4096×4096,
batch 64. Its converge report named lookup acceleration on this kernel as
the next step. This feature evaluates that step honestly: same
representation, same artifact, same protocol — only the kernel changes.

## User story

As an HPSI developer, I can execute `Y = X Wᵀ` from the Feature 003 VQ
dim 4 representation through a lookup kernel that precomputes, per input
group, the partial product of every codebook center with the input group,
and gathers each output row's contribution by code — and I can compare
its latency, allocation and output against the slab kernel measured in
the same run, so the speedup (or lack of it) is a measured fact.

## Scope

In scope:

1. `codebook_lookup_kernel` in `hpsi/codec.py` (production): generic over
   subvector dim and K, so it serves VQ dim 4 and the Feature 002 dim 8
   representation unchanged.
2. Benchmark `benchmarks/feature004.py`: Feature 003 protocol (4096×4096,
   seed 20261208, held-out batch 64, warmup + 7 trials) measuring slab
   kernel (before) and lookup kernel (after) interleaved in the same run,
   plus secondary batch sensitivity (batch 1/8/64).
3. Tests in `tests/test_feature004.py`.

Out of scope: additive-variant lookup, GPU kernels, per-group scales,
real-model quality claims, format changes (the artifact is byte-identical
to Feature 003's VQ dim 4 artifact), the D-15 fixture (G0 untouched).

## Functional requirements

- FR-001: Per input group `g`, the kernel builds only the partial-product
  table `T = centers @ x_g.T` of shape `K × batch` (fp32) and accumulates
  `yt += T[codes[:, g]]` into an `m × batch` fp32 accumulator, returned
  as `batch × m`. No `m × n` allocation, no decoded weight slab, no dense
  `W` (dense counter stays 0).
- FR-002: The codes transpose (`n/dim × m` uint8, same byte count as the
  codes) is built inside the kernel so its cost is inside the measured
  latency; no precomputation is hidden outside the timing.
  *Amended 2026-12-11 (transposed-layout follow-up; origin: converge
  004/005 disclosure + `docs/ideas-inventory-2026-12-11.md`):* codes are
  now stored in transposed layout by the representation, so the
  transpose is paid once at representation construction (load/encode
  time) and is **outside** kernel timing and peak accounting; benchmark
  notes must disclose this, and pre-amendment results (transpose inside
  the kernel) are not directly comparable without re-measurement.
  Artifact bytes and format are unchanged (`codes.tobytes()` identical);
  storing the transposed layout *in the artifact* would change payload
  byte order and remains a format/descriptor decision (spec 007).
- FR-003: Output matches the slab kernel and the test-only decoded
  reference within fp32 tolerance; held-out error vs the FP16 reference
  is therefore the Feature 003 VQ dim 4 error, re-measured in-run.
- FR-004: Instrumentation records per kernel: latency (median/p95/min,
  interleaved trials), dense bytes materialized (0), max slab bytes
  (slab kernel) / max lookup table bytes (lookup kernel), tracemalloc
  peak incremental allocation, groups processed.
- FR-005: Benchmark records environment, seeds, sizes, artifact bytes
  (actual `.hpsi` container size, as in Feature 003) and the before/after
  verdict from measured medians only. No speedup claim beyond the run.

## Acceptance criteria

- AC-001: Lookup output matches slab kernel output (max abs diff at fp32
  rounding scale) and held-out error equals the slab kernel's.
- AC-002: Lookup median latency at 4096×4096, batch 64 is lower than the
  slab kernel's in the same interleaved run — or the negative result is
  reported with the numbers, unvarnished.
- AC-003: No dense materialization; max lookup table is `K × batch` fp32;
  allocation peak far below the dense FP16 tensor size.
- AC-004: Existing tests keep passing; new tests cover lookup vs slab /
  decoded reference (dim 4 and dim 8), allocation ceiling and benchmark
  smoke.

## Clarifications (resolved)

- "Lookup" here is exact partial-product lookup over codebook centers
  (README §2.3): the table depends on the runtime input group, so it is
  rebuilt per group per call; it is not a cache of calibration answers
  and cannot memorize inputs. Held-out inputs are used for error, as
  before.
- The arithmetic trade: slab kernel multiplies `batch × dim @ dim × m`
  per group; lookup multiplies `K × dim @ dim × batch` per group and
  gathers/adds `m × batch`. Lookup wins when `K << m`; the gather is the
  new cost and is measured, not assumed away.
- Batch sensitivity is reported because the table is `K × batch`: at
  batch 1 the table is tiny and the gather dominates differently.
