# Feature 017 — Converge

Renumbered from 016 to 017: Feature 016 (triple-joint, PR #13) merged in parallel; its converge lists the adaptive shortlist as prototyped with no evidence in its favor — the measurement below is the evidence, on beam+pair+triple. Implemented per spec: `adaptive` in
`refine_additive_triples` (tiers 11/6 for budget 8, 7/4 for 6;
mean candidates 689/222 vs the fixed 729/343), FR-002 guard,
009 moments, default `False` reproduces 015 (015 suite green
unchanged). Representation/rate/kernels unchanged; D-15 G0
intact, with no synthetic fixture as a gate.

Synthetic 256x256 prototype (training `sample_size=8192,
iterations=8`): 3 stages beam+pair 8,5762e-5 → fixed 8 8,5712e-5,
adaptive 8 8,5701e-5, adaptive 6 8,5726e-5; 4 stages
2,4124e-5 → fixed 8 2,4108e-5, adaptive 8 2,4082e-5,
adaptive 6 2,4109e-5.

512x512 measurement (script `benchmarks/feature017.py`, separate
folder): i.i.d. Gaussian `generate_matrix(512, 512, seed=7)`,
training `sample_size=16384, iterations=10`, beam 8, pair 1 pass
shortlist 16, triple 1 pass, held-out batch 64, cumulative
times from one run on this shared VM (noisy):

| Stages | Pipeline | Weight MSE | vs beam+pair | Encode |
|---|---|---|---|---|
| 3 | beam+pair | 5,1907e-5 | — | 42,70 s |
| 3 | +triple fixed 8 | 5,1848e-5 | −0,11% | 48,59 s |
| 3 | +triple adaptive 8 | 5,1809e-5 | −0,19% | 47,81 s |
| 3 | +triple adaptive 6 | 5,1853e-5 | −0,10% | 46,41 s |
| 4 | beam+pair | 1,5435e-5 | — | 47,13 s |
| 4 | +triple fixed 8 | 1,5377e-5 | −0,38% | 61,42 s |
| 4 | +triple adaptive 8 | 1,5347e-5 | −0,57% | 64,04 s |
| 4 | +triple adaptive 6 | 1,5377e-5 | −0,38% | 59,49 s |

Same bytes within each stage count (3,384
bits/weight at 3; 4,509 at 4). Reading: for the same mean candidate
budget, reallocating to the highest-residual quartile buys
~1,5–1,7x the fixed triple's gain (−0,19%/−0,57% vs −0,11%/−0,38%);
and adaptive 6, with ~30% of fixed 8's candidates (222 vs 729
mean), ties its MSE at both stage counts. Held-out rel. L2
tracks it at 4 stages (0,08860 → 0,08835 adaptive 8) and stays
stable at 3 (0,16268). Kernel latency is the same
representation; medians vary with noise — no kernel gain
is claimed.

Honest: synthetic i.i.d. weights have a well-behaved residual tail;
structured real weights may amplify or erase the
effect, and nothing here measures a real tensor or 4096 scale (T007, G0).
Proven: residual-based allocation dominates fixed width in
MSE/candidate on this synthetic, with a never-worse-than-input guard.
Not proven: transfer to a real model. The default remains
fixed (015); adaptive is an explicit offline-encoder option.

Tests: `tests/test_adaptive_shortlist.py` (9 tests: 3/4-stage
guard, strict improvement, adaptive ≤ fixed on the fixture,
budget 6, weighted, `stages<3`, determinism, validation,
benchmark smoke). Full suite OK; static test-method
count: 213 (204 previous + 9 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row
lookup behind the lineage decision, 4-opt, beam-joint by
restart, adaptive tiers in the pair as well (013).
