# Feature 012 — Beam-aware joint additive training

Origin: open follow-up in the Feature 011 converge ("beam in codebook
training") and out of scope in spec 011 ("Beam search in codebook
*training* (AQ-style joint learning with beam)"). No real fixture
(D-15 G0 remains blocked; no synthetic fixture substitutes for that
gate), no format change, no D1–D5 decision (Feature 007
untouched) and no main × Rust lineage decision: the representation is
exactly that of Features 003/005 (`AdditiveRepresentation`, same
stages/K/dim and byte count) and the kernels do not change.

## Problem

Features 008 and 011 compose poorly in one order and well in the other, and neither
of them closes the loop:

- 008 (`refine_additive_joint`) refits centers and codes by block
  descent, but code reassignment is one stage at a time
  (greedy by coordinates) and the final recoding is greedy; starting from
  a representation already beam-encoded, the joint candidate
  greedily recoded can lose the beam gain and the guard returns the
  input without improving anything (measured in this feature's converge).
- 011 (`encode_additive_beam`) searches for better codes, but over
  frozen codebooks trained for greedy assignments: the centers
  are never refit for the assignments the beam chooses.

The missing alternation is: beam chooses codes → centers are
refit (mean, or moment-weighted mean) for *those*
codes, stage by stage taking the others into account → beam
recodes over the new centers → repeat while the measured distortion
improves.

## Requirements

- FR-001: `refine_additive_beam_joint(w, rep, passes=2, beam_width=8,
  refinement_passes=2, moments=None)` alternates, per pass: (a) sequential
  refit of each stage's centers as the mean of
  `subvector - contribution of the other stages` over the subvectors
  assigned by the current codes (an empty cluster keeps its center;
  with `moments`, weighted mean and a coordinate with zero total weight
  keeps its center — same criterion as Features 008/009), with the
  already-refit centers of earlier stages applying to the
  later ones within the same pass; (b) fp16 rounding of the centers
  and full recoding by `encode_additive_beam` (Feature 011,
  with the same `beam_width`/`refinement_passes`/`moments`).
- FR-002 (guards): the starting point is the best measured between the
  input representation and the beam over its codebooks; each
  pass is only accepted if the candidate's measured distortion (weight MSE,
  or weighted distortion with `moments`) is strictly lower than that
  of the current best — otherwise the alternation stops and returns the
  current best (repeating the pass from the same point would reproduce
  the same candidate). So the result is never worse than the input nor
  than the pure beam over the input codebooks, in the chosen
  distortion.
- FR-003: Rate unchanged: same `codes`/`codebooks` in shape and
  bytes; kernels 003/005 consume them unchanged; no artifact byte
  changes meaning.
- FR-004: Deterministic, no RNG; validation in the codec's pattern
  (`passes` int `>= 1`, `beam_width`/`refinement_passes` validated
  as in Feature 011, shape of `w` equal to the representation's,
  finiteness, `moments` via `_check_moments`). Parameter validation
  happens before any encode.
- FR-005: `train_additive_beam_joint(w, stages, ..., joint_passes=2,
  beam_width=8, moments=None)` = greedy training (weighted if
  `moments`) + beam + `refine_additive_beam_joint`, same training parameters
  as Feature 003/008. With `moments=None` the path is
  plain-MSE; with moments, training/beam/refit use Feature 009's weighted
  criterion end to end.
- FR-006 (cost disclosure): encoder-side only. Dominant cost:
  up to `passes + 1` full beam encodings (the initial one plus one per
  accepted or attempted pass), each already including the greedy encode of
  Feature 011's guard; plus, per pass, a refit
  `O(stages * m * n)` with dense fp32 copies of subvectors/approximation
  of `w` (same memory discipline as the 008 encoder). No
  kernel latency number is claimed; encode time measured at
  test scale goes to the converge and to the synthetic benchmark
  (`benchmarks/feature012.py`, separate folder) with the exact
  configuration. Measurement at 4096 and on a real tensor remain pending
  (cost/G0).

## Out of scope

Beam search during stage-by-stage greedy training (residual),
additive per-group scales, full/off-diagonal Hessian, real
tensor/real rate-distortion (G0), format/descriptor change
(Feature 007, D1–D5), Rust lineage, row lookup, GPU/MoE/
low-rank/outliers (roadmap).

## Acceptance

- AC-001: Result distortion `<=` input and `<=` pure beam over
  the input codebooks in the tests (2 and 4 stages, with and without
  `moments`), same byte count.
- AC-002: Strict improvement over the pure beam in the synthetic test
  case (the alternation closes a gain that neither 008 nor 011 closes
  alone); additional passes never worsen.
- AC-003: Bit-for-bit determinism across calls; lookup kernel
  checks against the decoded reference; validation rejects invalid
  inputs without an unhandled exception.
- AC-004: Full suite green; no old artifact in
  `benchmarks/results/` touched (the new benchmark writes only
  `feature012.*` and refuses to overwrite, B-08 pattern).
