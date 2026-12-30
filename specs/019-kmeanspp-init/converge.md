# Feature 019 — Converge

Implemented per spec: `init="kmeans++"` (D² sampling,
moment-weighted in the 009 variant) in `train_codebook`,
`train_codebook_weighted`, `train_additive_codebooks` and
`train_additive_codebooks_weighted`, via the
`_initial_centers` helper. Default `init="forgy"` reproduces the
historical training exactly (bit-for-bit equality test). Representation,
rate and kernels unchanged; D-15 G0 intact, with no synthetic fixture
as a gate. Does not duplicate the 018 fronts under way (pair-joint and
adaptive shortlist in pair); if one of them renumbers to 019 on
merge, this one renumbers in the rebase.

Synthetic benchmark recorded in
`benchmarks/results/feature019.md` (script
`benchmarks/feature019.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, pair 1 pass
shortlist 16, held-out batch 64, cumulative times from one
run on this shared VM (noisy):

| Stages | Pipeline | Weight MSE | vs Forgy | Held-out rel. L2 |
|---|---|---|---|---|
| 2 | beam+pair, Forgy 10 it | 1,7913e-4 | — | 0,30134 |
| 2 | beam+pair, k-means++ 10 it | 1,7862e-4 | −0,29% | 0,30209 |
| 2 | beam+pair, k-means++ 5 it | 1,8091e-4 | +0,99% | 0,30333 |
| 4 | beam+pair, Forgy 10 it | 1,5435e-5 | — | 0,08860 |
| 4 | beam+pair, k-means++ 10 it | 1,5363e-5 | −0,46% | 0,08876 |
| 4 | beam+pair, k-means++ 5 it | 1,5510e-5 | +0,49% | 0,08950 |

Same bytes within each stage count (2,259
bits/weight at 2; 4,509 at 4). 256x256 prototype
(`sample_size=8192`): 4 stages −3,0% in favor of k-means++, 2
stages +0,45% against — intermittent gain by scale/stages.

Honest reading: at the same iterations, k-means++ buys
−0,29%/−0,46% weight MSE at 512x512, but held-out rel. L2
worsens slightly in both cases (batch 64, plausible noise —
reported as is) and half the iterations does not pay: it loses to
10-iteration Forgy at both stage counts. It is not a default switch
nor a multi-restart (014) substitute; it is an encoder option with a
small, intermittent gain on synthetic i.i.d. Structured real
weights can amplify or erase the effect, and nothing here measures a
real tensor or 4096 scale (T007, G0). Proven: a deterministic
option, bit-for-bit compatible in the default, same rate.
Not proven: transfer to a real model or survival of the
gain after beam-joint/triple-joint (refit centers).

Tests: `tests/test_kmeanspp_init.py` (7 tests: default identical
to Forgy, determinism, improvement on the 256/4-stage fixture,
weighted, degenerate sample, validation, benchmark smoke).
Full suite OK; static test-method count: 220
(213 previous + 7 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row lookup
behind the lineage decision, 4-opt, beam-joint per
restart, composing `init` with multi-restart (014) and measuring k-means++
under beam-joint/triple-joint.
