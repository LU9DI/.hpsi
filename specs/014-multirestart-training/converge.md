# Feature 014 — Converge

Implemented: `train_additive_multirestart` (4 restarts by default,
seeds `seed + r * 10007`, phase 1 greedy training + greedy encode +
measured distortion per restart retaining only baseline and best greedy,
phase 2 beam 011 + pair 013 on both candidates, returns the best
measured; on a tie the baseline stays). Representation, rate and kernels
unchanged; no old result in `benchmarks/results/`
touched.

Synthetic benchmark recorded in `benchmarks/results/feature014.md`
(script `benchmarks/feature014.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, pair 1 pass shortlist
16, restarts 4, held-out batch 64, cumulative encode times
(training included) from a single run on this shared VM
(noisy; ratios are order of magnitude, not latency):

| Stages | Pipeline | Weight MSE | vs baseline | Encode |
|---|---|---|---|---|
| 2 | beam+pair 1 restart | 1.7913e-4 | — | 7.90 s |
| 2 | multi-restart 4 (014) | 1.7828e-4 | −0.47% | 17.47 s |
| 4 | beam+pair 1 restart | 1.5435e-5 | — | 18.50 s |
| 4 | multi-restart 4 (014) | 1.5435e-5 | 0.00% | 62.48 s |

Same artifact bytes within each stage count
(2.259 bits/weight at 2 stages; 4.509 at 4). At 4 stages the
result is the baseline itself (the guard returned restart 0: the
greedy finalist did not beat the baseline in the final pipeline), so
MSE and held-out rel. L2 are identical. At 2 stages MSE drops
−0.47%, but the 64-row held-out rel. L2 worsens slightly
(0.30134 → 0.30182) — within the noise of a small batch, and
reported as is: a weight-MSE gain did not become a measured held-out
gain in this case. Lookup-kernel latency is the same
representation/kernel; the recorded medians (14.1–38.8 ms) vary
due to VM noise — no kernel gain is claimed.

Prototype with all 4 restarts fully evaluated (beam+pair on
all of them, 512x512): 2 stages final MSE per restart 1.7913e-4 /
1.7894e-4 / 1.7906e-4 / 1.7828e-4 (the greedy finalist was
restart 3, also the best final — the selection got it right); 4 stages
1.5435e-5 / 1.5451e-5 / 1.5502e-5 / 1.5473e-5 (baseline was the
best final, but the best greedy was restart 1 — greedy-only selection
without a guard would have delivered worse than the baseline; the
guard avoided that at the cost of the second final pipeline).

Weighted (009, 256x256 prototype, heterogeneous synthetic moments
`exp(N(0,1))` seed 1, weighted training/beam/pair, same
configuration): weighted distortion 3.1344e-4 → 3.0913e-4
(−1.37%, 2 stages) and 3.0323e-5 → 3.0150e-5 (−0.57%, 4
stages), at ~2.7x/~3.2x the baseline time on this VM. Smaller scale
than the plain benchmark; the reading is signal only, not directly
comparable with the 512 numbers.

Honest reading: the plain gain is small and intermittent (−0.47%
at 2 stages, 0% at 4) for 2.2x–3.4x the encode time — more
expensive than expected, because greedy encode + per-restart measurement
are not cheap at 4 stages and phase 2 pays for two final pipelines.
On synthetic i.i.d. weights the variance between restarts is
small; real weights have structure (correlation, outliers, per-channel
scale) that can amplify or erase that variance, and nothing here
measures a real tensor, real activations or 4096 scale (T007, G0).
What is proven: multi-restart with a finalist never delivers
worse than the baseline at the same rate in synthetic, captures the
gain when a restart wins (plain 2 stages, weighted 2/4) and the
guard is necessary (4-stage case). Not proven: that the encode cost
pays off on a real model or at scale — as a pipeline default, it is
not justified by these numbers; as an encoder option when encode is
offline and cheap relative to use, it remains available and guarded.

Tests: `tests/test_multirestart_training.py` (9 tests: guard vs
baseline 2/4 stages, strict improvement where a restart wins,
`restarts=1` identical to the baseline, `pair_passes=0`, weighted,
determinism, kernel vs reference, validation, benchmark smoke). Full
suite: 186 tests, OK
(177 previous + 9).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row-wise
lookup behind the lineage decision, 3-opt/adaptive shortlist,
beam-joint per restart.
