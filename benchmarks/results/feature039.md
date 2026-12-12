# Feature 039 — joint code entropy on the real tensor

Fixture: `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, 166029852 bytes, SHA-256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` (verified before use; 94 tensors). Tensor: `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` F16 512x2048, encode protocol identical to Feature 024 (sample 32768 x 10 iterations, k-means++, beam 8).

Adjacent-stage joint entropy (Feature 026, synthetic-only) measured on real-tensor codes. Plug-in MI is biased upward in the sparse K^2 regime; the shuffle baseline (same marginals, no pairing) estimates that bias, and the credible joint gain is the excess over shuffle. Diagnostic only: no format/rate/kernel change, entropy-model and random-access overhead ignored, one tensor of a small model, no model-quality claim. D-15 G0 remains not approved.

| Variant | Encode s | Weight MSE | Fixed bpw | Marginal floor bpw | Chain floor bpw | Plug-in gain bpw | Excess (vs shuffle) gain bpw |
|---|---|---|---|---|---|---|---|
| additive2 | 32.39 | 8.3317e-05 | 2.0000 | 1.9591 | 1.8982 | 0.0608 | 0.0165 |
| additive4 | 84.40 | 8.5352e-06 | 4.0000 | 3.8721 | 3.7121 | 0.1600 | 0.0349 |

Per-pair MI (bits/code): plug-in / Miller-Madow / shuffle / excess.

- additive2 stages [0, 1]: 0.4864 / 0.2386 / 0.3546 / 0.1319 (joint bins used 45552/65536, n=131072)
- additive4 stages [0, 1]: 0.4659 / 0.2165 / 0.3545 / 0.1114 (joint bins used 45824/65536, n=131072)
- additive4 stages [1, 2]: 0.3973 / 0.1629 / 0.3333 / 0.0640 (joint bins used 43096/65536, n=131072)
- additive4 stages [2, 3]: 0.4170 / 0.2156 / 0.3134 / 0.1036 (joint bins used 37101/65536, n=131072)
