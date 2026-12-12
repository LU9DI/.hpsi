# Feature 022 — beam-joint in multi-restart final pipeline

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, restarts 4, joint passes 0/1, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_multirestart4_mixed_joint0 | 63.31 | 2.259 | 1.7799e-04 | 0.30311 | 22.077 |
| additive2_multirestart4_mixed_joint1 | 82.00 | 2.259 | 1.7219e-04 | 0.29649 | 15.625 |
| additive2_multirestart4_forgy_joint1 | 69.92 | 2.259 | 1.7218e-04 | 0.29719 | 14.376 |
| additive4_multirestart4_mixed_joint0 | 77.94 | 4.509 | 1.5100e-05 | 0.08830 | 67.974 |
| additive4_multirestart4_mixed_joint1 | 139.79 | 4.509 | 1.4279e-05 | 0.08584 | 88.162 |
| additive4_multirestart4_forgy_joint1 | 170.09 | 4.509 | 1.4519e-05 | 0.08624 | 29.429 |
