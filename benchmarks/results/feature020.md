# Feature 020 — k-means++ init in multi-restart training

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, restarts 4 (half = 2), seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_multirestart4_forgy | 42.52 | 2.259 | 1.7828e-04 | 0.30182 | 27.433 |
| additive2_multirestart4_kmeanspp | 34.03 | 2.259 | 1.7799e-04 | 0.30311 | 38.720 |
| additive2_multirestart2_kmeanspp | 17.51 | 2.259 | 1.7799e-04 | 0.30311 | 14.285 |
| additive4_multirestart4_forgy | 57.59 | 4.509 | 1.5435e-05 | 0.08860 | 28.838 |
| additive4_multirestart4_kmeanspp | 59.50 | 4.509 | 1.5100e-05 | 0.08830 | 27.953 |
| additive4_multirestart2_kmeanspp | 47.89 | 4.509 | 1.5100e-05 | 0.08830 | 29.101 |
