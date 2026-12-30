# Feature 008 — Converge

Implemented: `refine_additive_joint` (block descent over
centers+codes, with an MSE guard after fp16 rounding) and
`train_additive_joint` (greedy + encode + refinement). Representation,
rate and kernels unchanged; no file in `benchmarks/results/`
touched and no benchmark number claimed.

Synthetic measurement at test scale (not a benchmark; constitution
principle 3): Gaussian matrix `generate_matrix(512, 512, seed=7)`,
greedy training `sample_size=16384, iterations=10`, refinement
`passes=3`, on this VM:

| Stages | Greedy MSE | Joint MSE | Gain | Refinement time |
|---|---|---|---|---|
| 2 | 1,9701e-4 | 1,9104e-4 | -3,03% | 2,3 s |
| 4 | 2,1815e-5 | 2,0692e-5 | -5,15% | 4,9 s |

Same codes/codebooks bytes in both cases. Honest reading:
a real but modest gain on synthetic i.i.d. weights, at the cost of
~1 extra encode per pass on the encoder side; it says nothing about
a real tensor. Whether it is worth paying at 4096 scale (encode already costs tens
of seconds) is a future measurement decision, recorded as T005
blocked by cost/G0.

Tests: `tests/test_joint_additive.py` (7 tests: monotonicity
2/4 stages, strict improvement, increasing passes, determinism,
kernel vs reference, end-to-end, validation) + features 003/005
green in the same round (18 tests).

Still open: real rate-distortion (G0), activation calibration,
row lookup and the other inventory items behind the lineage
decision; integrity/descriptor behind D1-D5 (Feature 007).
