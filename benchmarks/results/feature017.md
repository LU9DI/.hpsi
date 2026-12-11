# Feature 017 — adaptive-shortlist triple refinement

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, triple passes 1, triple shortlist 8, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive3_beam_pair | 42.70 | 3.384 | 5.1907e-05 | 0.16268 | 85.741 |
| additive3_beam_pair_triple8_adaptive | 47.81 | 3.384 | 5.1809e-05 | 0.16268 | 97.502 |
| additive3_beam_pair_triple6_adaptive | 46.41 | 3.384 | 5.1853e-05 | 0.16282 | 100.024 |
| additive3_beam_pair_triple8 | 48.59 | 3.384 | 5.1848e-05 | 0.16277 | 89.230 |
| additive4_beam_pair | 47.13 | 4.509 | 1.5435e-05 | 0.08860 | 77.665 |
| additive4_beam_pair_triple8_adaptive | 64.04 | 4.509 | 1.5347e-05 | 0.08835 | 94.572 |
| additive4_beam_pair_triple6_adaptive | 59.49 | 4.509 | 1.5377e-05 | 0.08842 | 74.493 |
| additive4_beam_pair_triple8 | 61.42 | 4.509 | 1.5377e-05 | 0.08842 | 80.219 |
