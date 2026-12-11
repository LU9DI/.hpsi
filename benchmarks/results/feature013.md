# Feature 013 — pairwise additive code refinement

Size 512x512, batch 64, beam 8, beam-joint passes 2, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_beam | 4.57 | 2.259 | 1.7938e-04 | 0.30162 | 14.093 |
| additive2_beam_pair | 5.21 | 2.259 | 1.7913e-04 | 0.30134 | 22.389 |
| additive2_beam_joint | 10.95 | 2.259 | 1.7048e-04 | 0.29417 | 14.016 |
| additive2_beam_joint_pair | 11.61 | 2.259 | 1.7017e-04 | 0.29373 | 14.040 |
| additive4_beam | 10.12 | 4.509 | 1.5546e-05 | 0.08880 | 27.608 |
| additive4_beam_pair | 13.83 | 4.509 | 1.5435e-05 | 0.08860 | 27.894 |
| additive4_beam_joint | 26.32 | 4.509 | 1.4095e-05 | 0.08476 | 27.629 |
| additive4_beam_joint_pair | 30.08 | 4.509 | 1.4027e-05 | 0.08455 | 28.332 |
