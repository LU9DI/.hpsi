# Feature 015 — Converge

Implemented: `refine_additive_triples` (1 pass, shortlist 8 by
default, incumbent always a candidate, per-pass guard against the
input, moments 009, `stages < 3` returns the input). Representation,
rate and kernels unchanged; no old result in
`benchmarks/results/` touched.

Synthetic benchmark recorded in `benchmarks/results/feature015.md`
(script `benchmarks/feature015.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, pair 1 pass shortlist 16,
triple 1 pass shortlist 8, held-out batch 64, cumulative encode
times (training included) from a single run on this shared
VM (noisy; ratios are order of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs beam+pair | Encode |
|---|---|---|---|---|
| 3 | beam+pair | 5,1907e-5 | — | 36,67 s |
| 3 | beam+pair+pair | 5,1907e-5 | ≈0,00% | 43,77 s |
| 3 | beam+pair+triple8 | 5,1848e-5 | −0,11% | 43,46 s |
| 4 | beam+pair | 1,5435e-5 | — | 55,21 s |
| 4 | beam+pair+pair | 1,5433e-5 | −0,01% | 63,38 s |
| 4 | beam+pair+triple8 | 1,5377e-5 | −0,38% | 70,18 s |

Same artifact bytes within each stage count
(3,384 bits/weight at 3 stages; 4,509 at 4). The second pair pass
confirms 2-opt saturation (≈0 in both cases) costing about the same
as the triple at 3 stages; the triple is the step that still buys
MSE. Held-out rel. L2: 3 stages worsens slightly
(0,16268 → 0,16277) despite the lower MSE — batch-64 noise,
reported as is; 4 stages improves (0,08860 → 0,08842).
Lookup kernel latency is the same representation/kernel; recorded
medians (75,6–94,4 ms) vary with VM noise — no kernel gain
is claimed.

Shortlist prototype (512x512, over beam+pair): 4 stages
shortlist 4/8/12 = −0,09%/−0,38%/−0,64% MSE; 3 stages
−0,02%/−0,12%/−0,27%. Shortlist 12 gains more at ~2,2x the time of 8
(13,1 s vs 5,9 s for the triple step alone, 4 stages) — it stays an explicit
option, default 8 due to the cubic cost.

Weighted (009, 256x256 prototype, heterogeneous synthetic moments
`exp(N(0,1))` seed 1, weighted training/beam/pair
`sample_size=8192, iterations=8`): weighted distortion
3,0604e-5 → 3,0526e-5 (−0,25%, 4 stages). Smaller scale/configuration
than the plain benchmark; the reading is sign-only.

Honest reading: the gain is small (−0,11%/−0,38%) but it is the largest
remaining refinement step over beam+pair on this ladder — larger
than an extra pair (≈0) and, at 4 stages, comparable to multi-restart
014 (−0,47% at 2 stages, 0% at 4) for a fraction of its extra cost.
On synthetic i.i.d. weights; real weights have structure that can
amplify or erase the gain, and nothing here measures a real tensor, real
activations or 4096 scale (T007, G0). What is proven: shortlist 3-opt
never delivers worse than the input at the same rate on
synthetic and escapes the pair local optimum. Not proven: that it
pays off on a real model or at scale.

Tests: `tests/test_triple_refinement.py` (9 tests: guard vs
beam+pair 3/4 stages, strict improvement, passes/shortlist never
worsen, weighted, `stages<3` unchanged, determinism, kernel vs
reference, validation, benchmark smoke). Full suite OK (exit 0); static test-method
count: 195 (186 previous + 9 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row lookup
behind the lineage decision, adaptive shortlist, 4-opt,
beam-joint per restart.
