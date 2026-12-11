# Feature 018 — pair-joint additive refinement

Size 4096x4096, batch 64, beam 8, beam-joint passes 2, pair passes 1, pair shortlist 16, joint008 passes 3, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude); the beam-joint branch time double-counts one pair pass (upper bound, see script). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive1_beam_pair | 87.09 | 1.002 | 8.0942e-05 | 0.57582 | 291.812 |
| additive1_beam_joint_pair | 337.03 | 1.002 | 7.9872e-05 | 0.57217 | 190.256 |
| additive1_beam_joint_pair_joint008 | 376.12 | 1.002 | 7.9375e-05 | 0.57042 | 132.318 |
| additive1_beam_joint_pair_pair_joint1 | 381.00 | 1.002 | 7.9658e-05 | 0.57146 | 363.704 |
| additive1_beam_joint_pair_pair_joint2 | 420.63 | 1.002 | 7.9501e-05 | 0.57095 | 237.258 |
| additive2_beam_pair | 900.38 | 2.004 | 2.3807e-05 | 0.31217 | 726.294 |
| additive2_beam_joint_pair | 1873.29 | 2.004 | 2.3170e-05 | 0.30844 | 365.697 |
| additive2_beam_joint_pair_joint008 | 2018.01 | 2.004 | 2.3170e-05 | 0.30844 | 400.103 |
| additive2_beam_joint_pair_pair_joint1 | 1996.74 | 2.004 | 2.3099e-05 | 0.30783 | 373.251 |
| additive2_beam_joint_pair_pair_joint2 | 2120.66 | 2.004 | 2.3090e-05 | 0.30774 | 623.604 |
