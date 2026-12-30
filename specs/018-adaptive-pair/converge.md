# Feature 018 — Converge

Implemented as specified: `adaptive` in
`refine_additive_pairs` (tiers 24/12 for budget 16, 18/9 for 12;
average candidates 283/165 vs 289 for fixed 16), FR-002 guard,
moments 009, default `False` reproduces 013 (013 suite green
unchanged). Representation/rate/kernels unchanged; D-15 G0
intact, no synthetic fixture as a gate.

Synthetic 256x256 prototype (training `sample_size=8192,
iterations=8`): beam 3 stages 8,5984e-5 → fixed 16 8,5762e-5,
adaptive 16 8,5730e-5, adaptive 12 8,5765e-5; 4 stages
2,4241e-5 → fixed 16 2,4124e-5, adaptive 16 2,4110e-5,
adaptive 12 2,4129e-5. At 2 stages the effect is negligible
(adaptive 16 −0,002% vs fixed 16).

512x512 measurement (script `benchmarks/feature018.py`, separate
folder): i.i.d. Gaussian `generate_matrix(512, 512, seed=7)`,
training `sample_size=16384, iterations=10`, beam 8, pair 1 pass,
held-out batch 64, cumulative times from one run on this shared VM
(noisy; fixed beam+pair reproduces the Feature 017 MSE values,
5,1907e-5/1,5435e-5):

| Stages | Pipeline | Weight MSE | vs beam | Encode |
|---|---|---|---|---|
| 3 | beam | 5,2178e-5 | — | 30,98 s |
| 3 | +fixed pair 16 | 5,1907e-5 | −0,52% | 39,78 s |
| 3 | +adaptive pair 16 | 5,1890e-5 | −0,55% | 40,98 s |
| 3 | +adaptive pair 12 | 5,1925e-5 | −0,48% | 38,56 s |
| 4 | beam | 1,5546e-5 | — | 45,48 s |
| 4 | +fixed pair 16 | 1,5435e-5 | −0,71% | 54,00 s |
| 4 | +adaptive pair 16 | 1,5423e-5 | −0,79% | 56,47 s |
| 4 | +adaptive pair 12 | 1,5438e-5 | −0,69% | 56,23 s |

Same bytes within each stage count (3,384
bits/weight at 3; 4,509 at 4). Reading: for the same average candidate
budget, reallocating to the highest-residual quartile buys
additional MSE over the fixed pair (−0,03%/−0,08% vs fixed 16 at 3/4
stages, ~6–11% more of the pair-step gain); and
adaptive 12, with ~57% of the fixed-16 candidates (165 vs 289
on average), lands within +0,02–0,04% of its MSE. Held-out rel. L2
follows at 3 stages (0,16268 → 0,16264 adaptive 16) and stays
stable at 4 (0,08860 fixed vs 0,08873 adaptive 16 — batch
noise). Kernel latency is the same representation; medians
vary with noise — no kernel gain is claimed.

Honest: synthetic i.i.d. weights have a well-behaved residual tail;
structured real weights may amplify or erase the
effect, and nothing here measures a real tensor or 4096 scale (T007, G0).
Proven: residual-based allocation dominates fixed width in
MSE/candidate in the pair as well, on this synthetic data, with a
never-worse-than-input guard. Not proven: transfer to a real
model. The default remains fixed (013); adaptive is an explicit option of the
offline encoder.

Tests: `tests/test_adaptive_pair.py` (9 tests: guard 3/4
stages, strict improvement, adaptive ≤ fixed on the fixture,
budget 12, weighted, `stages<2`, determinism, validation,
benchmark smoke). Static count of test methods: 222
(213 previous + 9 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row-wise
lookup behind the lineage decision, 4-opt, beam-joint per
restart, composing adaptive pair + adaptive triple (017) in the
same ladder and measuring the interaction.
