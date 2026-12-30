# Feature 020 — Converge

Implemented as specified: `init` in `train_additive_multirestart`
passed through to all restarts (baseline included), plain and
weighted, validated before training. Default `init="forgy"`
reproduces Feature 014 exactly (equality test; and the
benchmark below reproduces 014's MSEs: 1,7828e-4 / 1,5435e-5).
The guard compares against the 1-restart pipeline with the same init.
Representation, rate, and kernels unchanged; D-15 G0 intact, with no
synthetic fixture as a gate.

Synthetic benchmark recorded in
`benchmarks/results/feature020.md` (script
`benchmarks/feature020.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, pair 1 pass
shortlist 16, held-out batch 64, cumulative times from one
run on this shared VM (noisy — e.g.: 2-stage Forgy
slower than k-means++ is not an init effect, it is noise):

| Stages | Pipeline | Weight MSE | vs mr4 Forgy | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | multi-restart 4, Forgy | 1,7828e-4 | — | 0,30182 | 42,5 |
| 2 | multi-restart 4, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 34,0 |
| 2 | multi-restart 2, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 17,5 |
| 4 | multi-restart 4, Forgy | 1,5435e-5 | — | 0,08860 | 57,6 |
| 4 | multi-restart 4, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 59,5 |
| 4 | multi-restart 2, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 47,9 |

Same bytes within each stage count (2,259
bits/weight at 2; 4,509 at 4). At both stage counts, mr2 k-means++
delivers exactly the same result as mr4 k-means++ (the
winner was among the first 2 restarts) for ~half/~80% of the
measured time; and against 019's 1-restart k-means++
(1,7862e-4 / 1,5363e-5), the restarts still buy
−0,35%/−1,71% — the mechanisms do not cancel each other out on this synthetic data.

Honest reading: composing the two gains at both stage counts in weight
MSE (−0,16%/−2,17% over mr4 Forgy), with the gain
concentrated at 4 stages; held-out rel. L2 worsens at 2
stages (0,30182 → 0,30311, batch 64, plausible noise —
reported as is) and improves at 4 (0,08860 → 0,08830). That
mr2 ties mr4 here is a fact of this seed, not a rule: with
another seed the winning restart may be the 3rd/4th. This is not a change of
init or restart default; it is an encoder option guarded
against the same init. Structured real weights may amplify or
erase the effect, and nothing here measures a real tensor or 4096 scale
(T006, G0). Proven: deterministic composition, bit-for-bit
compatible at the default, guard preserved, same rate. Not
proven: transfer to a real model, stability of the
mr2=mr4 tie across seeds, survival under
beam-joint/triple-joint.

Tests: `tests/test_multirestart_kmeanspp.py` (7 tests: default
identical to Forgy, `restarts=1` k-means++ identical to the manual
pipeline, guard vs same init, determinism/difference, weighted
with guard, validation, benchmark smoke). Full suite: 236 tests, OK
(229 previous + 7 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row
lookup behind the lineage decision, 4-opt, beam-joint per
restart, measuring k-means++ under beam-joint/triple-joint, mixed init
per restart.
