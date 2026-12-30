# Feature 013 — Additive pair refinement (2-opt with shortlist)

Origin: gap left by Features 003/008/011/012. Coordinate
refinement (003) swaps the code of **one** stage at a time; beam
(011) searches prefixes; beam-joint (012) refits centers for the
beam codes. None of them, given fixed centers and the other
stages, re-optimizes **two stages at the same time**: a coordinate
local optimum can hide a better pair that no isolated swap
reaches. No real fixture (D-15 G0 remains blocked; no synthetic
fixture replaces that gate), no format change, no D1–D5
decision (Feature 007 untouched) and no main × Rust lineage decision: the
representation is exactly that of Features 003/005
(`AdditiveRepresentation`, same stages/K/dim and byte count) and
the kernels do not change. Alternatives measured in a prototype in this round and
not chosen: beam in greedy residual training (worse than the standard
on 512x512/4 stages after beam and after beam-joint) and training
multi-restart (~0,5–1% gain at 4x the training cost, with no per-
subvector guarantee) — numbers in the converge.

## Problem

With fixed centers, for each subvector and each pair of stages (s, t),
the target `subvector - contribution of the other stages` admits an exact optimal
pair among K² combinations — too expensive at K=256 for every
subvector in this Python reference (a naive prototype did not finish in
useful time). But each stage's plausible centers are few:
the `shortlist` closest to the target, individually. Re-optimizing the
pair exactly within the product of the two shortlists (always including
the current pair) is a cheap 2-opt and never worsens the subvector.

## Requirements

- FR-001: `refine_additive_pairs(w, rep, passes=1, shortlist=16,
  moments=None)` walks, per pass, all stage pairs
  (s < t) in order; for each subvector, it builds each pair stage's
  shortlist as the `shortlist` centers with the lowest individual
  distortion against the target (MSE, or moments-weighted distortion
  from Feature 009), **plus the current code** (even if outside the
  shortlist), and chooses the pair with the lowest exact distortion within the
  product of the shortlists. Ties: first index in the order
  (shortlist sorted by code, current last).
- FR-002 (monotonicity): since the current pair is always among the
  candidates, no step increases any subvector's distortion
  (exact arithmetic). Measured guard per pass: a pass is only accepted
  if the measured distortion (weight MSE, or weighted with `moments`)
  is `<=` that of the current best; otherwise stop and return the current
  best. Hence the result is never worse than the input and additional
  passes never worsen the measured result.
- FR-003: Rate unchanged: same `codes`/`codebooks` in shape and
  bytes (centers are not touched); kernels 003/005 consume them
  unchanged; no artifact byte changes meaning.
- FR-004: Deterministic, no RNG; validation following the codec
  pattern (`passes` int `>= 1`, `shortlist` int in `1..MAX_CODEBOOK_K`,
  `rep` is an `AdditiveRepresentation` with shape equal to `w`'s,
  finiteness, `moments` via `_check_moments`), before any
  refinement. `shortlist >= K` is the exact pair (all combinations),
  with buffers bounded by adaptive chunking.
- FR-005 (cost disclosure): encoder-side only. Per pass and per
  pair: `O((m*n/dim) * (K*dim + shortlist²))` — individual distances
  for the shortlists plus the shortlist product — with dense fp32
  copies of subvectors/approximation of `w` (same memory
  discipline as the 008/012 encoder) and score buffers bounded by
  adaptive chunking (~4M fp32 elements). No kernel latency
  number is claimed; encode time measured at test scale goes to the
  converge and to the synthetic benchmark (`benchmarks/feature013.py`,
  separate folder) with the exact configuration. Measurement at 4096 and on a real
  tensor remain pending (cost/G0).

## Out of scope

Stage triples (3-opt), per-subvector adaptive shortlist,
center refitting inside the pair step (that is 012), beam in greedy
residual training and multi-restart (measured and deferred, see converge),
additive per-group scales, full/off-diagonal Hessian, real
tensor/real rate-distortion (G0), format/descriptor change
(Feature 007, D1–D5), Rust lineage, row lookup,
GPU/MoE/low-rank/outliers (roadmap).

## Acceptance

- AC-001: Result distortion `<=` input in the tests (2 and 4
  stages, with and without `moments`, over greedy, beam and beam-joint),
  same byte count and codebooks identical to the input's.
- AC-002: Strict improvement over beam and over beam-joint in the synthetic
  test case; additional passes never worsen; a larger shortlist
  never worsens (in measured distortion, up to the guard).
- AC-003: Bit-for-bit determinism across calls; lookup kernel
  matches the decoded reference; validation rejects invalid
  inputs without an unhandled exception; 1 stage returns the input.
- AC-004: Full suite green; no old artifact in
  `benchmarks/results/` touched (the new benchmark writes only
  `feature013.*` and refuses to overwrite, B-08 pattern).
