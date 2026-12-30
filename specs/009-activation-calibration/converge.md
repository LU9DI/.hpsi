# Feature 009 — Converge

Implemented: `diagonal_moments` (normalized, calibration only),
`train_codebook_weighted` and `encode_codebook_weighted` (distortion
weighted by `E[x_j^2]` per coordinate). Feature 004
representation/rate unchanged; moments do not persist in the artifact.

Synthetic measurement at test scale (not a benchmark, not a real
claim): `w = generate_matrix(512, 512, seed=7)`, VQ dim 4 K=256,
`sample_size=65536, iterations=25`; synthetic activations with per-column
scale `exp(sigma * N(0,1))`, disjoint calibration and held-out
(256 rows each, rng seed 1), moments from calibration only:

| sigma | pure held-out rel. L2 | weighted rel. L2 | pure weight MSE | weighted weight MSE |
|---|---|---|---|---|
| 0,5 | 0,30646 | 0,26315 | 1,846e-4 | 2,569e-4 |
| 1,0 | 0,30817 | 0,14843 | 1,846e-4 | 5,945e-4 |
| 1,5 | 0,30442 | 0,08489 | 1,846e-4 | 8,451e-4 |

Honest reading: the more heterogeneous the activation, the larger the output
gain at the same rate — and the worse the weight MSE, which is exactly the
trade-off. With i.i.d. activations (sigma=0) the expected gain is ~0 by
construction. Nothing here measures a real model; real activations remain
blocked (T005/G0).

Tests: `tests/test_activation_calibration.py` (6 tests: held-out
gain at the same rate, normalization/scale invariance, uniform
moments ≈ pure, determinism, zero moment, validation).

Follow-up implemented in the same round: weighted additive
(`train_additive_codebooks_weighted` + `encode_additive_weighted`,
same greedy+refinement structure as Feature 003 with a weighted
criterion). Synthetic 512x512, sigma=1, 2 stages dim 8,
sample 16384/iterations 10: held-out rel. L2 0,31789 (pure) ->
0,16595 (weighted), weight MSE 1,97e-4 -> 7,94e-4. Weighted joint (008 x 009) implemented next:
`refine_additive_joint(..., moments=...)`, guard by weighted
distortion, pure path bit-identical.
Weighted INT also implemented (`quantize_int_weighted`, scale search
by weighted MSE): synthetic 512x512 sigma=1, held-out rel. L2
INT4 0,10026 -> 0,08043, INT2 0,37692 -> 0,32251.
