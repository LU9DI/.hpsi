# Feature 016 — triple-joint additive refinement

Size 512x512, batch 64, beam 8, beam-joint passes 2, pair passes 1, pair shortlist 16, triple shortlist 8 (wide 12), train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude); the beam-joint branch time double-counts one pair pass (upper bound, see script). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive3_beam_pair | 22.10 | 3.384 | 5.1907e-05 | 0.16268 | 56.149 |
| additive3_beam_joint_pair_triple8 | 63.03 | 3.384 | 4.7976e-05 | 0.15635 | 70.703 |
| additive3_beam_joint_pair_triple12 | 70.21 | 3.384 | 4.7912e-05 | 0.15617 | 84.508 |
| additive3_beam_joint_pair_triple_joint1 | 73.34 | 3.384 | 4.7296e-05 | 0.15505 | 105.947 |
| additive3_beam_joint_pair_triple_joint2 | 82.64 | 3.384 | 4.7272e-05 | 0.15499 | 78.103 |
| additive4_beam_pair | 44.19 | 4.509 | 1.5435e-05 | 0.08860 | 106.419 |
| additive4_beam_joint_pair_triple8 | 162.80 | 4.509 | 1.3981e-05 | 0.08448 | 88.870 |
| additive4_beam_joint_pair_triple12 | 203.75 | 4.509 | 1.3952e-05 | 0.08435 | 123.200 |
| additive4_beam_joint_pair_triple_joint1 | 209.29 | 4.509 | 1.3724e-05 | 0.08374 | 90.930 |
| additive4_beam_joint_pair_triple_joint2 | 252.47 | 4.509 | 1.3710e-05 | 0.08370 | 95.954 |
