# Feature 012 — Converge

Implemented: `refine_additive_beam_joint` (beam →
sequential centroid refit for the beam codes → beam alternation,
with guards against the input and against pure beam and stopping when a
pass does not improve) and `train_additive_beam_joint` (greedy training,
weighted if `moments`, + beam + alternation). Representation, rate,
kernels and format unchanged; no old result in
`benchmarks/results/` touched.

Synthetic benchmark recorded in `benchmarks/results/feature012.md`
(script `benchmarks/feature012.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, joint 3 passes,
beam-joint 2 passes, held-out batch 64, cumulative encode times
(training included) from a single run on this shared VM
(noisy; ratios are orders of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs greedy | vs beam | Encode |
|---|---|---|---|---|---|
| 2 | greedy (003) | 1,9701e-4 | — | — | 3,25 s |
| 2 | joint (008) | 1,9104e-4 | −3,03% | — | 5,17 s |
| 2 | beam (011) | 1,7938e-4 | −8,95% | — | 7,35 s |
| 2 | joint → beam (008→011) | 1,7559e-4 | −10,87% | −2,11% | 11,86 s |
| 2 | beam-joint (012) | 1,7048e-4 | −13,47% | −4,96% | 21,85 s |
| 4 | greedy (003) | 2,1815e-5 | — | — | 8,06 s |
| 4 | beam (011) | 1,5546e-5 | −28,74% | — | 21,65 s |
| 4 | beam-joint (012) | 1,4095e-5 | −35,39% | −9,33% | 44,08 s |

Same artifact bytes within each stage count
(2,259 bits/weight at 2 stages; 4,509 at 4). Held-out rel. L2
tracks the MSE (2 stages: 0,31906 greedy → 0,30162 beam →
0,29417 beam-joint; 4 stages: 0,10521 → 0,08880 → 0,08476).
Lookup-kernel latency is the same representation/kernel in every
variant; the recorded medians (14,7–35,0 ms) vary from VM noise,
not from the feature — no kernel gain is claimed.

Weighted (009, same `w`, 2 stages, synthetic activations sigma=1,
disjoint 256-row calibration moments, disjoint 256-row
held-out): weighted distortion 5,3476e-5 (weighted greedy) →
4,2063e-5 (beam) → 3,9812e-5 (beam-joint, −5,35% vs beam); held-out
rel. L2 0,16595 → 0,14810 → 0,14377; weight MSE 7,9426e-4 →
6,1257e-4 → 6,0003e-4.

Observation that motivated the feature, measured in the prototype with the same
configuration: `refine_additive_joint` (008) starting from the beam
representation returns the input with no gain (MSE identical to beam's, 2 and 4
stages) — greedy re-encoding loses the beam gain and the guard
rejects the candidate. The 012 alternation is what unlocks center
refitting for beam assignments.

Honest reading: the gain over pure beam is real but smaller than beam's
over greedy (−4,96%/−9,33% vs −8,95%/−28,74%) and costs
~3,0x/2,0x the beam pipeline's encode time in this Python
reference (up to 3 full beams, each with 011's guard greedy). It is an
encoder gain at the same rate, on synthetic i.i.d. weights —
which are not a real tensor: real weights have structure (correlation,
outliers, per-channel scale) that can amplify or erase this gain, and
nothing here measures a real tensor, real activations or 4096 scale (T006,
G0). Proven capability: beam↔centroid alternation better than
pure beam and than joint→beam, at the same rate, on synthetic data. Not
proven: value on a real model and acceptable cost at scale.

Tests: `tests/test_beam_joint_additive.py` (10 tests:
monotonicity vs input/beam 2/4 stages, strict improvement over
beam, increasing passes, weighted, determinism, kernel vs
reference, plain/weighted end-to-end, validation, benchmark
smoke). Full suite: 168 tests, OK (158 previous + 10).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row
lookup behind the lineage decision, beam in greedy residual
training.
