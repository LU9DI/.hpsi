# Feature 018 — adaptive-shortlist pair refinement

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive3_beam | 30.98 | 3.384 | 5.2178e-05 | 0.16331 | 206.117 |
| additive3_beam_pair16_adaptive | 40.98 | 3.384 | 5.1890e-05 | 0.16264 | 96.470 |
| additive3_beam_pair12_adaptive | 38.56 | 3.384 | 5.1925e-05 | 0.16284 | 107.010 |
| additive3_beam_pair16 | 39.78 | 3.384 | 5.1907e-05 | 0.16268 | 170.473 |
| additive4_beam | 45.48 | 4.509 | 1.5546e-05 | 0.08880 | 78.896 |
| additive4_beam_pair16_adaptive | 56.47 | 4.509 | 1.5423e-05 | 0.08873 | 93.098 |
| additive4_beam_pair12_adaptive | 56.23 | 4.509 | 1.5438e-05 | 0.08865 | 74.571 |
| additive4_beam_pair16 | 54.00 | 4.509 | 1.5435e-05 | 0.08860 | 77.410 |
