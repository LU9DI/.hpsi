# Feature 035 — native batch=1 kernel (research)

Origin: delegated D-15 G0 decision (PR #24) — G0 NOT approved;
among the blockers, speed: the NumPy lookup kernel is
slower than INT/FP16 and encode/batch=1 remain slow. Token-by-token
decode is batch=1, the critical path for running a heavy
model locally with very low memory. G0-09 (T10/T15/T17/T18)
belongs to the Rust/manifest lineage and is not executable on this VM without
cargo; it is not replaced by this feature.

## Scope and limits

- Single-thread C prototype in `benchmarks/` (separate research;
  production `hpsi/` untouched), same additive representation/rate
  (uint8 codes in transposed layout, fp16 codebooks),
  no format change, no dense materialization.
- Extra memory beyond inputs/output: a table of K floats + one
  stage of fp32 centers, independent of m*n.
- Batch=1 measurement vs NumPy lookup, dense FP16, and INT at the same
  stage rate, synthetic codes/centers (kernel
  timing; error only vs the NumPy reference in the same representation).
- No model-quality/full-inference claim;
  **D-15 G0 remains not approved**. Promotion to production requires
  its own spec, a packaged build, and validation on a real model.

## Requirements

- FR-001: `benchmarks/native_batch1_kernel.c` validates arguments
  (null/dimensions/K<=256/dim<=32) and returns an error without partial
  success; correct fp16->fp32 conversion incl. subnormal/zero.
- FR-002: `benchmarks/feature035.py` compiles with the system cc
  in a temporary directory (flags recorded, -O3 fallback),
  validates input in the wrapper, and writes a json/md report.
- FR-003: offline tests in `tests/test_feature035_native_kernel.py`
  (skip without cc/NumPy) against the production NumPy kernel.
