# Feature 010 — Kernel allocation limits (opt-in)

Origin: remainder of finding M-06 from the audit ("m/n/batch/stages
ceilings in the kernels; requires a decision/spec"), recorded in
ideias-HPSI.md.
Decision made here, in the mold of the reader's `STRICT_LIMITS`: opt-in
profile, default unchanged — whoever does not pass `limits=` accepts
exactly what they accepted before, benchmarks do not change contract.

## Requirements

- FR-001: `KernelLimits(max_m, max_n, max_batch, max_stages,
  max_accumulator_bytes)` frozen and validated (ints `>= 1`).
- FR-002: Every kernel (`fp16`, `int`, codebook slab/lookup, scaled
  lookup, additive slab/lookup) accepts keyword-only `limits=` and
  checks `m`, `n`, `batch`, `stages` (additive) and fp32 accumulator
  bytes `m x batch` before allocating the accumulator; a violation is
  a deterministic `ValueError` naming the ceiling.
- FR-003: `STRICT_KERNEL_LIMITS` (m/n 16384, batch 1024, stages 8,
  accumulator 64 MiB) admits all recorded benchmarks
  (4096x4096, batch 64, 4 stages) with headroom.
- FR-004: Bit-identical output with and without limits when within the
  ceilings; `limits` of the wrong type is `TypeError`.

## Out of scope

Ceilings in the encoder/training (offline, data owner), changing the
default to limited (would be a contract break; owner's decision),
time/CPU limits.
