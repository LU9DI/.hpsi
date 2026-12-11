# Feature 015 — triple additive refinement

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, triple passes 1, triple shortlist 8, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive3_beam_pair | 36.67 | 3.384 | 5.1907e-05 | 0.16268 | 81.987 |
| additive3_beam_pair2 | 43.77 | 3.384 | 5.1907e-05 | 0.16267 | 87.478 |
| additive3_beam_pair_triple8 | 43.46 | 3.384 | 5.1848e-05 | 0.16277 | 82.134 |
| additive4_beam_pair | 55.21 | 4.509 | 1.5435e-05 | 0.08860 | 75.570 |
| additive4_beam_pair2 | 63.38 | 4.509 | 1.5433e-05 | 0.08863 | 82.625 |
| additive4_beam_pair_triple8 | 70.18 | 4.509 | 1.5377e-05 | 0.08842 | 94.350 |
