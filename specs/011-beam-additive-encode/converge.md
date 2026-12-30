# Feature 011 — Converge

Implemented: `encode_additive_beam` (beam search per subvector over
existing codebooks + coordinate refinement + distortion guard
against the greedy encoder, with a moments-weighted variant from
Feature 009). Representation, rate, kernels and format
unchanged; no file in `benchmarks/results/` touched and no
benchmark number claimed.

Synthetic measurement at test scale (not a benchmark; constitution
principle 3): Gaussian matrix `generate_matrix(512, 512, seed=7)`,
greedy codebooks `sample_size=16384, iterations=10`, 2-pass
refinement on both paths, times from a single run on this shared
VM (noisy; ratios are orders of magnitude, not latency):

| Stages | Encoder | Weight MSE | vs greedy | Encode time |
|---|---|---|---|---|
| 2 | greedy+ref (003) | 1,9701e-4 | — | 0,43 s |
| 2 | beam 4 | 1,8154e-4 | −7,85% | 1,94 s (4,5x) |
| 2 | beam 8 | 1,7938e-4 | −8,95% | 2,85 s (6,6x) |
| 2 | beam 16 | 1,7872e-4 | −9,28% | 4,66 s (10,9x) |
| 2 | joint (008) | 1,9104e-4 | −3,03% | 0,93 s (refinement) |
| 2 | beam 8 over joint codebooks | 1,7559e-4 | −10,87% | 2,73 s |
| 4 | greedy+ref (003) | 2,1815e-5 | — | 0,91 s |
| 4 | beam 4 | 1,6792e-5 | −23,03% | 4,19 s (4,6x) |
| 4 | beam 8 | 1,5546e-5 | −28,74% | 7,59 s (8,3x) |
| 4 | beam 16 | 1,4813e-5 | −32,10% | 12,64 s (13,9x) |

Beam times include the guard's greedy encode. Same
codes/codebooks bytes in every row (2 stages: 65.536 + 8.192;
4 stages: 131.072 + 16.384). The MSE was identical across the three
scoring/selection variants tested during development (direct,
quadratic expansion, partition), which checks the implementation through
independent paths.

Weighted (009, same `w`, 2 stages, synthetic activations sigma=1,
disjoint 256-row calibration moments, disjoint 256-row
held-out): weighted distortion 5,9321e-5 (greedy) → 4,2729e-5
(beam 8, −27,97%); held-out rel. L2 0,17596 → 0,14888; weight MSE
7,6768e-4 → 5,6446e-4 (here beam improves both, because the weighted
greedy search is a worse local optimum; not a general guarantee).

Honest reading: the gain is large for the same rate and grows with the
stages — the greedy+refinement local optimum is weak at 4 stages —
but the encoder cost is 4,5–8,3x greedy at beam 4/8 in this
Python reference, and beam 16 already shows diminishing returns at
2 stages. Beam 4 captures most of the gain at half the cost of
beam 8. It combines with joint (008): beam over joint codebooks is
the best number in the table. Nothing here measures a real tensor, real
activations or 4096 scale (T005, G0); synthetic i.i.d. weights may
overestimate or underestimate the gain on real weights. Proven
capability: better encoder search at the same rate, on synthetic data.
Not proven: value on a real model and acceptable cost at scale.

Tests: `tests/test_beam_additive.py` (9 tests: monotonicity
2/4 stages, strict improvement, beam 1 ≈ greedy, 1 stage, without
guarded refinement, weighted, determinism, kernel vs
reference, validation).

Still open: real rate-distortion and 4096 scale (G0/cost),
beam in codebook training, integrity/descriptor behind D1–D5
(Feature 007), row lookup behind the lineage decision.
