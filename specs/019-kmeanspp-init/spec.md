# Feature 019 — k-means++ initialization in codebook training

Origin: a gap in training (003/008/009). `train_codebook` initializes
centers by Forgy (k uniform sample points without replacement);
Lloyd from poorly spread initial centers falls into a worse local
optimum, and multi-restart (014) pays for whole restarts to mitigate
that. k-means++ (Arthur & Vassilvitskii, 2007 — a known technique,
not an HPSI invention) samples each next center with
probability proportional to the squared distortion to the nearest
already-chosen center, spreading the initialization. A hypothesis to measure,
not assumed: same iteration budget, lower final MSE after
beam+pair. No real fixture (D-15 G0 remains blocked; no
synthetic fixture substitutes for that gate), no format change, no
D1–D5 decision (Feature 007 untouched), and no lineage decision:
same representation, same stages/K/dim and bytes; kernels do not
change. It does not duplicate the ongoing 018 fronts (pair-joint and
adaptive pair shortlist): this feature is only training initialization.
The default remains Forgy, reproducing current behavior
exactly (same RNG sequence).

Synthetic prototype (seed 7, training `sample_size=16384,
iterations=10`, beam 8, pair shortlist 16): 512x512, MSE after
beam+pair — 2 stages Forgy 1,7913e-4 vs k-means++ 1,7862e-4
(−0,29%); 4 stages 1,5435e-5 vs 1,5363e-5 (−0,46%). At 256x256
(`sample_size=8192`): 4 stages −3,0%, but 2 stages +0,45%
(worse). In other words: intermittent gain, dependent on scale/stages
— hence an explicit option with an unchanged default, not a default
change.

## Requirements

- FR-001: `init="kmeans++"` in `train_codebook`,
  `train_codebook_weighted`, `train_additive_codebooks`, and
  `train_additive_codebooks_weighted`. First center uniform in the
  sample; each next one with probability ∝ distortion to the nearest
  center (weighted by `moments` in the 009 variant). If all
  distortion is zero (degenerate sample), a uniform center.
  `init="forgy"` (default) reproduces the current behavior exactly.
- FR-002: Rate/representation unchanged; kernels consume it without
  change. No MSE guard is promised: initialization is not guarded
  refinement — it can lose (measured at 256x256/2
  stages) and that is disclosed, not hidden.
- FR-003: Deterministic given the seed (same `default_rng(seed)`;
  sample sampling identical in both modes; only the choice of
  initial centers differs).
- FR-004: Validation before training: `init` outside
  `{"forgy", "kmeans++"}` raises `ValueError`; other validations
  intact. `k` larger than the sample raises `ValueError` in both
  modes (before: an RNG error in Forgy).
- FR-005 (disclosed cost): encoder-only. Initialization
  `O(k * sample_size * dim)` sequential in k (256 vectorized steps
  over the sample), with no new dense copies beyond one sample
  distortion vector.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature019.py`, same rate, beam+pair with Forgy training
  vs k-means++ (same iterations) and k-means++ with half the
  iterations, 2 and 4 stages. No real-tensor claim.

## Clarifications

- It does not compose with multi-restart (014) in this feature: `init` is not
  exposed there; composing is future work if the gain is confirmed.
- Changing the default would require evidence across more seeds/scales and
  a real tensor (G0); out of scope.
