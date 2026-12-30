# Feature 016 — Converge

Implemented: `refine_additive_triple_joint` (1 pass by default:
triple → center refit for the refined codes → triple,
refit-only candidate also evaluated, per-pass guard against the
input, moments 009, `stages < 3` returns the input).
Representation, rate and kernels unchanged; no old result in
`benchmarks/results/` touched.

Synthetic benchmark recorded in `benchmarks/results/feature016.md`
(script `benchmarks/feature016.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes,
pair 1 pass shortlist 16, triple shortlist 8 (wide 12), held-out
batch 64, cumulative encode times (training included; beam-joint
branch with one pair pass counted twice — upper bound
disclosed in the script) from a single run on this shared VM
(noisy; ratios are order of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs bj+pair+triple8 | Encode |
|---|---|---|---|---|
| 3 | beam+pair | 5,1907e-5 | — | 22,10 s |
| 3 | beam-joint+pair+triple8 | 4,7976e-5 | — | 63,03 s |
| 3 | beam-joint+pair+triple12 | 4,7912e-5 | −0,13% | 70,21 s |
| 3 | + triple-joint 1 pass | 4,7296e-5 | −1,42% | 73,34 s |
| 3 | + triple-joint 2 passes | 4,7272e-5 | −1,47% | 82,64 s |
| 4 | beam+pair | 1,5435e-5 | — | 44,19 s |
| 4 | beam-joint+pair+triple8 | 1,3981e-5 | — | 162,80 s |
| 4 | beam-joint+pair+triple12 | 1,3952e-5 | −0,21% | 203,75 s |
| 4 | + triple-joint 1 pass | 1,3724e-5 | −1,84% | 209,29 s |
| 4 | + triple-joint 2 passes | 1,3710e-5 | −1,94% | 252,47 s |

Same artifact bytes within each stage count
(3,384 bits/weight at 3 stages; 4,509 at 4). Held-out rel. L2
improves alongside (3 stages 0,15635 → 0,15505; 4 stages
0,08448 → 0,08374, batch 64). Lookup kernel latency is the same
representation/kernel; recorded medians (56–123 ms) vary with VM
noise — no kernel gain is claimed.

Prototypes that decided the feature (512x512, 4 stages, on top of
beam-joint+pair+triple8): center refit alone −1,79% relative
in ~0,1 s (captures almost the whole pass); extra
beam-joint+pair+triple pass −2,30% relative at ~2x the time of the
triple-joint round (caller composition, not duplicated); adaptive
shortlist 25%@12+75%@4 on top of beam+pair −0,62% ≈ fixed triple12
−0,64% with no time saving; 4-opt shortlist 4/5 on top of beam+pair
−0,04%/−0,09%, below triple8 (−0,38%). Adaptive and 4-opt
remain deferred with this evidence.

Weighted (009, 256x256 prototype, heterogeneous synthetic moments
`exp(N(0,1))` seed 1, weighted training/beam/beam-joint/pair/triple
`sample_size=8192, iterations=8`, 4 stages): weighted distortion
2,460221e-5 → 2,346941e-5 (−4,60%, 1 pass). Smaller scale/configuration
than the plain benchmark; the reading is signal only.

Honest reading: it is the largest single step on top of the best existing
composition since beam-joint — −1,42%/−1,84% (3/4 stages) where
widening the triple shortlist gains −0,13%/−0,21% — because the
centers were misaligned with the refined codes, not because code
search improved. On synthetic i.i.d. weights; real weights
have structure that may amplify or erase the gain, and nothing here measures
a real tensor, real activations or 4096 scale (T007, G0). What is
proven: alternating triple↔refit never delivers worse than the
input at the same rate on synthetic data and closes the 012×015 gap. Not
proven: that it pays off on a real model or at scale.

Tests: `tests/test_triple_joint.py` (9 tests: guard vs best
pipeline and vs input 3/4 stages, strict improvement, extra passes
never worse, weighted, `stages<3` unchanged, determinism,
kernel vs reference, validation, benchmark smoke). Full
suite OK (exit 0); static count of test methods:
204 (195 previous + 9 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row-wise
lookup behind the lineage decision, adaptive shortlist and 4-opt
(prototyped, no evidence in favor), beam-joint per restart,
pure refit for 1–2 stages.
