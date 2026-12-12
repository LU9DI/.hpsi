# Feature 025 — triple-joint in multi-restart final pipeline

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, restarts 4, joint passes 1, triple-joint passes 0/1, triple shortlist 8, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive3_multirestart4_mixed_joint1_triplejoint0 | 159.19 | 3.384 | 4.8880e-05 | 0.15866 | 82.156 |
| additive3_multirestart4_mixed_joint1_triplejoint1 | 109.49 | 3.384 | 4.7916e-05 | 0.15720 | 83.675 |
| additive4_multirestart4_mixed_joint1_triplejoint0 | 266.02 | 4.509 | 1.4279e-05 | 0.08584 | 80.393 |
| additive4_multirestart4_mixed_joint1_triplejoint1 | 454.00 | 4.509 | 1.3832e-05 | 0.08452 | 117.219 |
