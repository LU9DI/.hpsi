# Feature 018 — Converge

Implemented: `refine_additive_pair_joint` (1 pass by default:
pair → center refit for the refined codes → pair,
refit-only candidate also evaluated, per-pass guard, 009 moments;
with 1 stage the code step is exact re-encoding).
Representation, rate, and kernels unchanged; no old
`benchmarks/results/` result touched. It began as Feature 017 and was
renumbered to 018 on rebase over the adaptive shortlist
(Feature 017, PR 15) and then over k-means++ (Feature 019,
PR 17), without duplicating either.

Synthetic benchmark recorded in `benchmarks/results/feature018.md`
(script `benchmarks/feature018.py`, separate folder) ran at the
script's default size, 4096x4096 — a scale previous features had not
recorded — i.i.d. Gaussian matrix
`generate_matrix(4096, 4096, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes,
pair shortlist 16, held-out batch 64, cumulative encode times
(training included; beam-joint branch with one pair pass counted
twice — a disclosed upper bound in the script) from a single run on
this shared VM under contention from other fronts (very
noisy; ratios are orders of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs beam-joint+pair | Encode |
|---|---|---|---|---|
| 1 | beam | 8,0942e-5 | — | 87,09 s |
| 1 | beam-joint | 7,9872e-5 | — | 337,03 s |
| 1 | + joint 008 (3 passes) | 7,9375e-5 | −0,62% | 376,12 s |
| 1 | + pair-joint 1 pass | 7,9658e-5 | −0,27% | 381,00 s |
| 1 | + pair-joint 2 passes | 7,9501e-5 | −0,46% | 420,63 s |
| 2 | beam+pair | 2,3807e-5 | — | 900,38 s |
| 2 | beam-joint+pair | 2,3170e-5 | — | 1873,29 s |
| 2 | + joint 008 (3 passes) | 2,3170e-5 | 0,00% (input) | 2018,01 s |
| 2 | + pair-joint 1 pass | 2,3099e-5 | −0,31% | 1996,74 s |
| 2 | + pair-joint 2 passes | 2,3090e-5 | −0,35% | 2120,66 s |

Same artifact bytes within each stage count
(1,002 bits/weight at 1 stage; 2,004 at 2). Held-out rel. L2
improves along with it at 2 stages (0,30844 → 0,30783, batch 64).
Lookup-kernel latency is the same representation/kernel; recorded
medians (132–726 ms) vary with VM noise — no kernel gain
is claimed.

512x512 prototypes (same configuration): 2 stages over
beam-joint+pair (1,7017e-4): refit-only −0,72% relative,
pair→refit→pair 1,6865e-4 (−0,89%); joint 008 returned the input.
1 stage over beam-joint: −0,29%. 256x256/2 stages: −1,29%.
The relative gain shrinks with scale (−1,29% → −0,89% → −0,31%
at 256/512/4096, 2 stages) — honest reading: at 4096 the centers
are already better fitted to the codes (more subvectors per center),
and what remains is small, although the guard guarantees never worse at the
same rate. At 1 stage, joint 008 gains more than pair-joint
at 4096 (−0,62% vs −0,27%): with no pair to preserve, 008's
greedy re-encoding loses nothing and its 3 sequential refit
passes beat 1 pass here; the feature's value is at
2 stages, where 008 returns the input and triple-joint (016)
does not run.

Weighted (009): covered by a weighted-distortion guard test
(1 and 2 stages); no weighted benchmark recorded.

Honest reading: it closes the 1–2-stage gap from 016's converge
with a real but scale-decreasing gain, on synthetic i.i.d.
weights; real weights have structure that may amplify or erase the
gain, and nothing here measures a real tensor or real activations (G0). What is
proven: alternating pair↔refit never delivers worse than the
input at the same rate on synthetic data, including at 4096. Not
proven: that it pays off on a real model.

Tests: `tests/test_pair_joint.py` (8 tests: guard vs the best
pipeline and vs input at 1/2 stages, strict improvement, extra passes
never worse, weighted, determinism, kernel vs reference,
validation, benchmark smoke). Full suite OK locally on
main with 017+019 (count in the PR).

Still open: real-tensor rate-distortion (G0),
integrity/descriptor behind D1–D5 (Feature 007), row
lookup behind the lineage decision, 4-opt and beam-joint by
restart (prototyped/deferred), adaptive pair (parallel front
observed, not duplicated here).
