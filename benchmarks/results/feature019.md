# Feature 019 — k-means++ codebook initialisation

Size 512x512, batch 64, beam 8, pair passes 1, pair shortlist 16, train sample 16384 x 10 iterations (half = 5), seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_beam_pair_forgy | 14.92 | 2.259 | 1.7913e-04 | 0.30134 | 75.588 |
| additive2_beam_pair_kmeanspp | 15.71 | 2.259 | 1.7862e-04 | 0.30209 | 27.159 |
| additive2_beam_pair_kmeanspp_half | 19.88 | 2.259 | 1.8091e-04 | 0.30333 | 99.936 |
| additive4_beam_pair_forgy | 53.50 | 4.509 | 1.5435e-05 | 0.08860 | 85.658 |
| additive4_beam_pair_kmeanspp | 48.92 | 4.509 | 1.5363e-05 | 0.08876 | 112.720 |
| additive4_beam_pair_kmeanspp_half | 39.54 | 4.509 | 1.5510e-05 | 0.08950 | 80.299 |
