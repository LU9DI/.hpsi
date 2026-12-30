# Preregistration: smaller group + fp16 scale and per-channel AWQ in the linear VQ

Fixed BEFORE running (2026-12-18, HPSI overnight round). Do not change
a threshold after seeing a number. A negative gets the same prominence as a positive.
No existing gate is loosened; the production codec does not change because of this
experiment — at most it becomes a candidate for the 14B v7 sweep.

## Context

Current linear codec (7B approved 3,878x / aggregate PPL +1,04%;
14B failed, structural error in the linears): VQ dim=2, K=256
(4 bits/weight) + fp32 scale per (row, group=128), trained/encoded
with normalized diagonal moments `a = sqrt(E[x^2])`, no clipping.
Bytes/weight: 4 + 32/128 = 4,25 bpw (excluding codebook).

## Variants (same VQ, same moments, same k-means budget)

- `base_g128_fp32`: current codec replicated (group 128, fp32 scale).
- `g64_fp16`: group 64, fp16 scale. Scale bytes identical to base
  (2/64 = 4/128 B/weight) → equal-bytes comparison.
- `g128_fp16`: group 128, fp16 scale (fewer bytes: 4,125 bpw).
- `awq_g128_fp32`: per-channel scale `s_j = (a_j/geomean(a))^alpha`,
  alpha in {0; 0,25; 0,5; 0,75; 1} chosen by the weighted calibration
  objective (alpha=0 = base always in the grid); encodes `W diag(s)` with
  adjusted moments `a'_j = a_j/s_j`, decodes dividing by `s`.
  Honest extra bytes: fp16 per column.

Honest bytes for each variant = codes + fp32 codebook (256x2) +
scales (+ AWQ vector). No download, everything seeded synthetic.

## Synthetic cases (512x1024, fixed seeds in the benchmark)

1. `iid`: iid Gaussian W; `a` lognormal sigma=1.
2. `colscale`: per-column scale of W lognormal sigma=0,7; `a` lognormal sigma=1.
3. `outlier`: 1% of columns with `a` x20; Gaussian W.
4. `blockscale`: scale per (row, block of 128) lognormal sigma=0,5
   (case that favors a smaller group — declared); `a` lognormal sigma=1.

Held-out: 256 independent samples `x_j ~ N(0, a_j^2)` (same diagonal
hypothesis as the codec objective — declared limitation, it is not PPL).
Metrics: held-out relative output MSE
`E||(W-Ŵ)x||²/E||Wx||²`, output cosine, relative weight MSE.

Declared deviation vs the Kaggle script: k-means with a sample of 16384 subvectors
and 12 iterations (script: 65536/25) due to the local CPU budget; identical
for all variants.

## Thresholds (fixed beforehand)

- Primary `g64_fp16` vs base: mean ratio (across cases) of held-out
  relative MSE <= 0,90 AND no case > 1,02 AND bytes <= base.
  Passing = candidate for the v7 sweep; failing = do not recommend.
- `awq_g128_fp32`: mean ratio <= 0,90 AND no case > 1,05 AND
  bytes <= 1,01x base.
- `g128_fp16`: ratio <= 1,01 on average and in each case (byte savings
  without measurable error cost).
