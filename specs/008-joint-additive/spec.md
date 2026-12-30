# Feature 008 — Jointly trained additive quantization

Origin: follow-up recorded in the converge of Features 003 and 006
("jointly trained additive quantization ... remain the open follow-ups")
and item 2 of `docs/ideas-inventory-2026-12-11.md`. No real fixture
(G0 remains blocked), no format change, no lineage
decision: the representation is exactly that of Feature 003/005
(`AdditiveRepresentation`, same stages/K/dim and byte count).

## Problem

Feature 003 training is greedy: each stage fits the residual of the
previous ones and the codebooks freeze; only the codes are refined at
encoding time. The centers are never refit taking the
other stages into account, even though the final error depends on the sum of all of them.

## Requirements

- FR-001: `refine_additive_joint(w, rep, passes=3)` alternates, per
  stage, (a) refitting the centers as the mean of
  `subvector - contribution of the other stages` over the assigned
  subvectors (an empty cluster keeps its center) and (b) reassigning the
  stage's codes to the nearest center for that target. Each
  half-step is optimal for the other block (block descent).
- FR-002: The weight MSE of the returned representation is never worse than
  that of the input: after rounding the centers to fp16 and re-encoding,
  the candidate is only returned if the measured MSE is `<=` that of the input;
  otherwise it returns the input.
- FR-003: Rate unchanged: same `codes`/`codebooks` in shape and
  bytes; kernels 003/005 consume them unchanged.
- FR-004: Deterministic, no RNG; input validation following the codec
  pattern (passes int `>= 1`, shape of `w` equal to that of the representation,
  finiteness).
- FR-005: `train_additive_joint(...)` = greedy training + encode +
  joint refinement, same training parameters as Feature 003.
- FR-006 (cost disclosure): encoder-side only; keeps dense fp32
  copies of subvectors/target of `w` and costs
  `O(passes * stages * (m*n/dim) * K * dim)` of nearest-center
  work, the same shape as one `encode_additive` per pass.
  No latency/benchmark number is claimed in this feature;
  measurement at benchmark scale (4096) and on a real tensor remain
  pending (G0).

## Out of scope

Beam-search AQ, additive per-group scales, activation calibration,
real tensor/real rate-distortion, format/descriptor change
(Feature 007, D1-D5), Rust lineage.

## Acceptance

- AC-001: Joint MSE `<=` greedy MSE in the tests (2 and 4 stages),
  with strict improvement in the synthetic 128x256 case.
- AC-002: Same byte count; lookup kernel matches the
  decoded reference; bit-for-bit determinism across calls.
- AC-003: Full suite green.
