# Feature 011 — Beam-search additive encoding

Origin: a follow-up named as out of scope in Feature 008 ("Beam-search
AQ") and in Feature 003 ("beam-search AQ codebook learning"). No
real fixture (D-15 G0 remains blocked; no synthetic fixture
substitutes for that gate), no format change, no D1–D5 decision
(Feature 007 untouched), no lineage decision: the representation is
exactly that of Features 003/005 (`AdditiveRepresentation`, same
stages/K/dim and byte count), the codebooks are those already trained
by the existing paths, and the kernels do not change.

## Problem

Current additive encoding is greedy per stage: the code at stage
`s` is the nearest center to the residual from the previous stages, and
coordinate refinement (2 passes) only swaps one code at a time.
A locally optimal prefix can block better combinations in the
following stages, and refinement cannot escape local minima that
would require swapping two codes at once. Beam search keeps the
`beam_width` best partial prefixes per subvector at each stage,
expanding all `K` centers of the next stage and pruning by
partial error — a wider search at the same rate.

## Requirements

- FR-001: `encode_additive_beam(w, codebooks16, dim=8, beam_width=8,
  refinement_passes=2, moments=None)` encodes each subvector by beam
  search stage by stage: it expands each beam state by all
  `K` centers of the stage, scores by the prefix's partial squared error
  (weighted by `moments` when given, Feature
  009's criterion), and keeps the `beam_width` smallest. Survivors ordered
  by (error, parent state, code); exact error ties at the partition
  boundary may swap survivors of equal distortion —
  deterministic on the same platform, with no effect on the FR-003 guard.
- FR-002: After the last stage, the best state goes through the same
  coordinate refinement as `encode_additive` /
  `encode_additive_weighted` (`refinement_passes`, default 2), which
  never increases the chosen objective's distortion.
- FR-003 (guard): the candidate's measured distortion (weight MSE, or
  weighted distortion with `moments`) is never worse than that of the
  corresponding greedy encoding with the same codebooks and
  passes: if it is, it returns the greedy one. Beam search with pruning does not by itself
  guarantee beating the greedy+refinement local optimum; the guard does.
- FR-004: Rate unchanged: same `codes`/`codebooks` in shape and
  bytes; 003/005 kernels consume them unchanged; no artifact byte
  changes meaning.
- FR-005: Deterministic, no RNG; validation following the codec pattern
  (`beam_width` int in `1..1024`, `refinement_passes` int `>= 0`,
  fp16 codebooks `(stages, K, dim)` with uniform `K` across stages,
  `moments` validated by `_check_moments`).
- FR-006 (cost disclosure): encoder-side only. Work
  `O(stages * (m*n/dim) * beam_width * K * dim)` for expansion/scoring
  plus partition/selection of `beam_width*K` candidates per subvector and
  stage, in addition to a full greedy encoding for the guard
  (FR-003) and refinement. Scoring memory bounded by an adaptive chunk
  (~4M fp32 elements in the `(chunk, beam, K)` buffer,
  independent of `beam_width`/`K` within the validated caps;
  scoring via `_nearest_codes`' quadratic expansion, with no
  `(beam, K, dim)` tensor). No kernel
  latency number is claimed; encode time measured at test
  scale goes to the converge with the exact configuration. Measurement at 4096
  and on a real tensor remain pending (cost/G0).

## Out of scope

Beam search in codebook *training* (joint AQ-style learning
with beam), additive per-group scales, full/off-diagonal Hessian,
real tensor/real rate-distortion (G0), format/descriptor change
(Feature 007, D1–D5), Rust lineage, row lookup.

## Acceptance

- AC-001: Beam distortion `<=` greedy in the tests (2 and 4 stages,
  with and without `moments`), same byte count.
- AC-002: `beam_width=1` reproduces the greedy distortion (the search degenerates
  to the greedy path) up to numerical scoring ties.
- AC-003: Bit-for-bit determinism across calls; lookup kernel
  checks against the decoded reference; validation rejects invalid inputs
  without an unhandled exception.
- AC-004: Full suite green; no `benchmarks/results/`
  artifact touched.
