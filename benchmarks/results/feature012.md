# Feature 012 — beam-aware joint additive training

Size 512x512, batch 64, beam 8, joint passes 3, beam-joint passes 2, train sample 16384 x 10 iterations, seed 7.

Synthetic Gaussian i.i.d. weights (seed 7) and held-out synthetic inputs; synthetic weights are not a real tensor and this is not a real-model claim (D-15 G0 fixture unavailable). Encode seconds are cumulative encoder time including codebook training, single run on a shared VM (noisy; read as order of magnitude). Codes stored in transposed layout by the representation (transpose paid at construction, outside kernel timing).

| Variant | Encode s (cumulative) | Bits/weight | Weight MSE | Held-out rel. L2 | Kernel median ms |
|---|---|---|---|---|---|
| additive2_greedy | 3.25 | 2.259 | 1.9701e-04 | 0.31906 | 18.032 |
| additive2_joint | 5.17 | 2.259 | 1.9104e-04 | 0.31250 | 14.747 |
| additive2_beam | 7.35 | 2.259 | 1.7938e-04 | 0.30162 | 16.768 |
| additive2_joint_then_beam | 11.86 | 2.259 | 1.7559e-04 | 0.29985 | 16.043 |
| additive2_beam_joint | 21.85 | 2.259 | 1.7048e-04 | 0.29417 | 15.201 |
| additive4_greedy | 8.06 | 4.509 | 2.1815e-05 | 0.10521 | 27.502 |
| additive4_beam | 21.65 | 4.509 | 1.5546e-05 | 0.08880 | 35.050 |
| additive4_beam_joint | 44.08 | 4.509 | 1.4095e-05 | 0.08476 | 28.466 |
