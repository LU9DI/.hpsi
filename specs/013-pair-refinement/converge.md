# Feature 013 — Converge

Implemented: `refine_additive_pairs` (2-opt over codes with
fixed centers: per pair of stages and subvector, exact pair within the
product of the shortlists of the centers individually closest to the
target, current code always a candidate, measured guard per pass,
009 moments supported). Representation, rate, centers, kernels and
format unchanged; no old result in
`benchmarks/results/` touched.

Synthetic benchmark recorded in `benchmarks/results/feature013.md`
(script `benchmarks/feature013.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes, pair
1 pass shortlist 16, held-out batch 64, cumulative encode times
(training included) from a single run on this shared VM
(noisy; ratios are order of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs base | Encode |
|---|---|---|---|---|
| 2 | beam (011) | 1.7938e-4 | — | 4.57 s |
| 2 | beam + pair (013) | 1.7913e-4 | −0.14% | 5.21 s |
| 2 | beam-joint (012) | 1.7048e-4 | — | 10.95 s |
| 2 | beam-joint + pair (013) | 1.7017e-4 | −0.18% | 11.61 s |
| 4 | beam (011) | 1.5546e-5 | — | 10.12 s |
| 4 | beam + pair (013) | 1.5435e-5 | −0.71% | 13.83 s |
| 4 | beam-joint (012) | 1.4095e-5 | — | 26.32 s |
| 4 | beam-joint + pair (013) | 1.4027e-5 | −0.48% | 30.08 s |

Same artifact bytes within each stage count
(2.259 bits/weight at 2 stages; 4.509 at 4). Held-out rel. L2
tracks the MSE (4 stages: 0.08880 beam → 0.08860 beam+pair;
0.08476 beam-joint → 0.08455 beam-joint+pair). Lookup-kernel latency
is the same representation/kernel in all variants; the recorded
medians (14.0–28.3 ms) vary due to VM noise, not the
feature — no kernel gain is claimed.

Weighted (009, same `w`, heterogeneous synthetic moments
`exp(N(0,1))` seed 1, weighted training/beam/pair, held-out of 256
rows with column scales `sqrt(momentos)`): weighted distortion
1.9132e-4 → 1.8982e-4 (−0.78%, 2 stages) and 1.9659e-5 → 1.9276e-5
(−1.94%, 4 stages); held-out rel. L2 0.25653 → 0.25553 and
0.08221 → 0.08137.

Shortlist and passes (prototype, 256x256, 4 stages, over the beam):
shortlist 4/16/32/256 (exact) give MSE 2.3978e-5 / 2.3913e-5 /
2.3838e-5 / 2.3734e-5 — diminishing returns and the exact costs ~25x the
shortlist 16 in this reference (24.0 s vs 0.9 s); additional
passes already saturated at the first pass in this case (guard ends
without worsening).

Alternatives measured in prototype in this round and not chosen:
beam in greedy residual training (residual of the following stages
computed by beam over the trained prefix) was **worse** than the
default at 512x512/4 stages after beam (1.5812e-5 vs 1.5546e-5)
and after beam-joint (1.4216e-5 vs 1.4095e-5), and identical at
2 stages by construction; training multi-restart (4 seeds per
stage, selection by residual) gained ~0.5–1.0% over the beam at 4x the
training cost, with no per-subvector guarantee — deferred, not rejected.

Honest reading: the pair gain is small (−0.14% to −0.71% plain,
−0.78%/−1.94% weighted) because beam + coordinate refinement +
center refit already leave few swappable pairs; in exchange it is the
cheapest step on the ladder (+0.6 s at 2 stages, +3.7 s at 4,
vs +6.4/+16.2 s for beam-joint over beam) and monotonic by
construction. It is an encoder gain at the same rate, on synthetic
i.i.d. weights — which are not a real tensor: real weights have
structure (correlation, outliers, per-channel scale) that can amplify
or erase this gain, and nothing here measures a real tensor, real
activations or 4096 scale (T007, G0). Proven capability: 2-opt with
shortlist better than beam and beam-joint alone, at the same rate, in
synthetic. Not proven: value on a real model and acceptable cost at scale.

Tests: `tests/test_pair_refinement.py` (9 tests: monotonicity vs
greedy/beam 2/4 stages, strict improvement over beam, increasing
passes and shortlist, weighted, 1 stage, determinism, kernel vs
reference, validation, benchmark smoke). Full suite: 177
tests, OK (168 previous + 9).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row-wise
lookup behind the lineage decision, training multi-restart,
3-opt/adaptive shortlist.
