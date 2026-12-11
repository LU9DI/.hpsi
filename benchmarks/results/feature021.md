# Feature 021 — mixed init per restart in multi-restart training

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, restarts 4 (half = 2), seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_multirestart4_forgy | 45.13 | 2.259 | 1.7828e-04 | 0.30182 | 14.855 |
| additive2_multirestart4_kmeanspp | 51.09 | 2.259 | 1.7799e-04 | 0.30311 | 25.537 |
| additive2_multirestart4_mixed | 44.89 | 2.259 | 1.7799e-04 | 0.30311 | 15.221 |
| additive2_multirestart2_mixed | 35.61 | 2.259 | 1.7799e-04 | 0.30311 | 19.919 |
| additive4_multirestart4_forgy | 76.44 | 4.509 | 1.5435e-05 | 0.08860 | 29.476 |
| additive4_multirestart4_kmeanspp | 67.76 | 4.509 | 1.5100e-05 | 0.08830 | 28.534 |
| additive4_multirestart4_mixed | 56.77 | 4.509 | 1.5100e-05 | 0.08830 | 32.022 |
| additive4_multirestart2_mixed | 37.92 | 4.509 | 1.5100e-05 | 0.08830 | 27.561 |
