# Feature 014 — multi-restart additive training

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, restarts 4, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_beam_pair | 7.90 | 2.259 | 1.7913e-04 | 0.30134 | 14.110 |
| additive2_multirestart4 | 17.47 | 2.259 | 1.7828e-04 | 0.30182 | 14.636 |
| additive4_beam_pair | 18.50 | 4.509 | 1.5435e-05 | 0.08860 | 29.321 |
| additive4_multirestart4 | 62.48 | 4.509 | 1.5435e-05 | 0.08860 | 38.761 |
