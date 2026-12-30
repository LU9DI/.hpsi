# Feature 014 — Additive training multi-restart with a guarded finalist

Origin: open item named in the Feature 013 converge
("training multi-restart", measured in a prototype and deferred: gain
~0,5–1% at 4x the training cost, with no per-subvector guarantee). Greedy
residual training (003) depends on the seeded k-means initialization
of each stage; a single restart can fall into a worse local optimum than
another restart with the same configuration. No real fixture (D-15 G0
remains blocked; no synthetic fixture replaces that gate),
no format change, no D1–D5 decision (Feature 007 untouched), and
no main × Rust lineage decision: the representation is exactly that
of Features 003/005 (`AdditiveRepresentation`, same
stages/K/dim and byte count) and the kernels do not change.

## Problem

Running the full pipeline (training → beam 011 → pair 013) for each
restart costs `restarts`x the whole pipeline, and beam/pair dominate the
encode cost at test scale. But selecting the restart by greedy
distortion alone can pick the wrong restart for the final
pipeline (512x512/4-stage prototype: the best greedy was not the
best beam+pair, and the best beam+pair was the baseline itself).
We need to capture most of the gain while paying only training+greedy
per extra restart, without ever delivering worse than the single-restart
pipeline.

## Requirements

- FR-001: `train_additive_multirestart(w, stages, dim=ADDITIVE_DIM,
  k=CODEBOOK_K, sample_size=65536, iterations=25,
  seed=SEED_CODEBOOK, restarts=4, beam_width=8, pair_passes=1,
  pair_shortlist=16, moments=None)` trains `restarts` sets of
  greedy residual codebooks with deterministic seeds
  `seed + r * 10007` (r = 0..restarts-1; restart 0 is exactly the
  standard `train_additive_codebooks` training with `seed`). With
  `moments` (009), training, greedy encode, beam, and pair use the
  weighted criterion.
- FR-002 (two-phase selection): phase 1 encodes each restart
  greedily (`encode_additive` / weighted) and measures distortion
  (weight MSE, or weighted with `moments`); it retains only the
  codebooks of restart 0 (baseline) and of the best greedy restart
  (tie: smallest r). Phase 2 runs the final beam (011) + pair
  (013, if `pair_passes >= 1`) pipeline on the baseline and, if distinct,
  on the greedy finalist, and returns the one with lower measured distortion
  (tie: baseline).
- FR-003 (monotonicity): since the baseline's final pipeline is
  always an evaluated candidate, the result is never worse, in
  measured distortion, than the single-restart pipeline with the same
  configuration (`train_additive_codebooks(seed)` → beam → pair).
  `restarts=1` returns exactly that pipeline. Additional restarts
  may not improve (greedy selection is a heuristic and can miss the
  best final among the non-finalists) — they never worsen it.
- FR-004: Rate unchanged: same `codes`/`codebooks` in shape and
  bytes as the single-restart pipeline; kernels 003/005 consume them without
  change; no artifact byte changes meaning.
- FR-005: Deterministic given the seeds; full validation before
  any training (codec standard): `restarts` int in
  `1..MAX_RESTARTS` (32), `stages >= 1`, `dim >= 1` dividing `n`,
  `k` in `1..MAX_CODEBOOK_K`, `sample_size >= 1`, `iterations >= 0`,
  `beam_width` in `1..MAX_BEAM_WIDTH`, `pair_passes >= 0` (0 skips the
  pair), `pair_shortlist` in `1..MAX_CODEBOOK_K`, finiteness of `w`,
  `moments` via `_check_moments`.
- FR-006 (cost disclosure): encoder-side only. Cost =
  `restarts`x (greedy training + greedy encode + measurement) + up to 2x
  (beam + pair). Memory: at most two codebook sets
  retained between phases, beyond the already-disclosed dense fp32 copies of the
  reused steps (003/011/013). No kernel latency number
  is claimed; encode time measured at test scale goes into the
  converge and the synthetic benchmark (`benchmarks/feature014.py`,
  separate folder) with the exact configuration. Measurement at 4096 and on a
  real tensor remains pending (cost/G0).

## Out of scope

Evaluating the final pipeline on all restarts (cost `restarts`x
beam+pair; the greedy phase is the filter), beam-joint (012) per restart,
k-means++ initialization or any other change to base training, 3-opt,
adaptive shortlist, additive per-group scales, full/off-diagonal
Hessian, real tensor/real rate-distortion (G0),
format/descriptor change (Feature 007, D1–D5), Rust lineage,
row lookup, GPU/MoE/low-rank/outliers (roadmap).

## Acceptance

- AC-001: Result distortion `<=` single-restart baseline pipeline
  in the tests (2 and 4 stages, with and without `moments`), same
  byte count; `restarts=1` identical to the baseline pipeline.
- AC-002: Strict improvement over the baseline in the synthetic test
  case where a non-baseline restart wins; more restarts never
  worsen the measured result relative to fewer restarts when the
  seed set of one contains the other's only via the baseline
  guard (no promise of monotonicity across counts, since the
  greedy finalist can change — only the guard against the baseline holds).
- AC-003: Bit-for-bit determinism across calls; lookup kernel
  checks against the decoded reference; validation rejects invalid inputs
  before training, with no unhandled exception.
- AC-004: Full suite green; no old artifact in
  `benchmarks/results/` touched (new benchmark writes only
  `feature014.*` and refuses to overwrite, standard B-08).
