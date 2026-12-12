# Feature 026 — adjacent-stage joint code entropy diagnostic

Size 1024x1024, batch 64, beam 8, greedy train + beam encode, train sample 16384 x 10 iterations, k-means++ init, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 remains not approved). Plug-in mutual information is biased upward when samples are scarce against the K^2 joint bins; Miller-Madow-corrected MI and a shuffled baseline (same marginals, destroyed pairing) are reported alongside. The chain floor covers adjacent dependence only and ignores codebook/index/context overhead and random-access cost; it is a wasted-rate diagnostic, not a format proposal. Encode seconds are single-run shared-VM order of magnitude.

| Variant | Pair | Samples | Joint bins used/total | Joint H bits/code | Conditional H bits/code | MI plug-in | MI Miller-Madow | MI shuffled baseline |
|---|---|---|---|---|---|---|---|---|
| additive2 | 0->1 | 131072 | 52699/65536 | 15.4318 | 7.4744 | 0.5120 | 0.2248 | 0.4069 |
| additive4 | 0->1 | 131072 | 52987/65536 | 15.4469 | 7.4902 | 0.4941 | 0.2053 | 0.4052 |
| additive4 | 1->2 | 131072 | 52611/65536 | 15.4622 | 7.4778 | 0.4373 | 0.1506 | 0.3998 |
| additive4 | 2->3 | 131072 | 45999/65536 | 15.2304 | 7.3152 | 0.4471 | 0.1967 | 0.3667 |

| Variant | Encode s | Bits/weight (artifact) | Independent floor bits/weight | Chain floor bits/weight | Chain floor MM bits/weight | Joint gain MM bits/weight | Weight MSE | Held-out rel. L2 |
|---|---|---|---|---|---|---|---|---|
| additive2 | 53.14 | 2.065 | 1.9930 | 1.9290 | 1.9652 | 0.0281 | 9.3927e-05 | 0.31045 |
| additive4 | 97.88 | 4.128 | 3.9523 | 3.7800 | 3.8839 | 0.0691 | 8.2843e-06 | 0.09233 |
