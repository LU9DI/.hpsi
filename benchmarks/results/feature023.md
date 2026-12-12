# Feature 023 — code-usage entropy diagnostic

Size 512x512, batch 64, beam 8, greedy train + beam encode, train sample 16384 x 10 iterations, k-means++ init, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). The entropy floor is for independent per-stage entropy coding and ignores cross-stage correlation, codebook/index overhead and random-access cost; it is a wasted-rate diagnostic, not a format proposal. Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude).

| Variant | Stage | Entropy bits/code | Waste bits/code | Dead centers | Perplexity |
|---|---|---|---|---|---|
| additive2 | 0 | 7.9513 | 0.0487 | 0 | 247.5 |
| additive2 | 1 | 7.9822 | 0.0178 | 0 | 252.9 |
| additive4 | 0 | 7.9481 | 0.0519 | 0 | 246.9 |
| additive4 | 1 | 7.9800 | 0.0200 | 0 | 252.5 |
| additive4 | 2 | 7.9084 | 0.0916 | 0 | 240.3 |
| additive4 | 3 | 7.7966 | 0.2034 | 0 | 222.3 |

| Variant | Encode s | Bits/weight (artifact) | Fixed bits/weight (codes) | Entropy floor bits/weight | Waste bits/weight | Weight MSE | Held-out rel. L2 |
|---|---|---|---|---|---|---|---|
| additive2 | 4.55 | 2.259 | 2.000 | 1.992 | 0.008 | 1.7898e-04 | 0.30251 |
| additive4 | 10.14 | 4.509 | 4.000 | 3.954 | 0.046 | 1.5528e-05 | 0.08960 |
