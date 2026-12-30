# Feature 026 — Converge

Implemented as specified: `joint_code_usage_stats` (read-only,
`AdditiveRepresentation` only) measures per adjacent pair
joint/conditional entropy and plug-in MI + Miller–Madow-corrected MI
(no clamp), and aggregates the independent floor (023) vs
the adjacent-chain floor in bits/weight. No format/rate/kernel
change; D-15 G0 remains NOT approved. The natural step from
025 (triple-joint on the 024 real tensor) and 4096 scale remain
open due to the full pipeline's cost; this round executed the
smaller item from the 023 converge (joint entropy between stages).

Synthetic benchmark in `benchmarks/results/feature026.md`
(script `benchmarks/feature026.py`, separate folder): i.i.d. Gaussian
1024x1024 seed 7, greedy k-means++ + beam 8, sample
16384x10, 131.072 codes/stage, same rate:

| Variant | Pair | Plug-in MI | Miller–Madow MI | Shuffled MI |
|---|---|---|---|---|
| 2 stages | 0->1 | 0,5120 | 0,2248 | 0,4069 |
| 4 stages | 0->1 | 0,4941 | 0,2053 | 0,4052 |
| 4 stages | 1->2 | 0,4373 | 0,1506 | 0,3998 |
| 4 stages | 2->3 | 0,4471 | 0,1967 | 0,3667 |

Honest reading: plug-in MI is dominated by estimator bias
(the shuffled baseline, with no pairing, already measures 0,37–0,41
bits/code with 131 thousand samples against 65.536 joint bins).
The first-order Miller–Madow correction under-corrects in this sparse
regime (0,15–0,22 remaining). The excess over the shuffled
baseline — the most credible estimate here — is 0,04–0,11
bits/code per pair: an adjacent joint gain of ~0,013
bits/weight at 2 stages and ~0,026 at 4 (~0,6% of the code
rate), before any context-model overhead and
random-access cost. That is: in this synthetic case there is real but small adjacent
correlation; joint entropy coding does not
pay for a format on this evidence, on top of 023's small marginal
waste. Nothing here measures a real tensor, where the
correlation may be larger.

Tests: `tests/test_joint_code_entropy.py` (7 tests: identical
stages MI=H, independent grid MI=0 with negative MM without
clamp, single stage with no pairs, MI sum at 3 stages,
non-mutation/determinism, invalid type, benchmark smoke),
7/7 OK. Full suite: 289 tests; the only initial failure was
pre-existing on main (the collision of the two Features 018 over
`benchmarks/feature018.py`, which broke the adaptive smoke) —
fixed in this round by restoring the adaptive benchmark as
`benchmarks/feature018_adaptive_pair.py` (from commit e729bcf, with
its own reports) and pointing the smoke at it; full suite
green on the rerun.

Still open: triple-joint and other pipelines on the real tensor
(024), 4096 scale, 4-opt, triple-joint/beam-joint on every
restart, integrity/descriptor behind D1–D5 (Feature 007),
row lookup behind the lineage decision, non-adjacent joint entropy
and joint entropy on a real tensor.
