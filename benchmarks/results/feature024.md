# Feature 024 — real-tensor evaluation (canonical D-15 G0 fixture)

Fixture: `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, 166029852 bytes, SHA-256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` (verified before use; 94 tensors). Tensor: `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` F16 512x2048, batch 64, beam 8, greedy train + beam encode, train sample 32768 x 10 iterations, k-means++ init.

Real weights from the canonical D-15 G0 fixture (identity verified by size + SHA-256 before use); held-out activations are synthetic Gaussian, not real activations, and nothing was fitted on them. One tensor of a small model: no model-quality (perplexity/logits) claim and no inference-speedup claim; latency is a shared-VM order of magnitude. The encoder holds a dense fp32 copy offline; the additive lookup kernel materializes no dense tensor (stats recorded, asserted). Codes transpose is paid at representation construction, outside kernel timing. This does not approve D-15 G0.

| Variant | Encode s | Artifact B | Bits/weight | vs F16 | Weight MSE | Held-out rel. L2 | Cosine | Latency median ms | Kernel peak incr. B | Dense materialized B |
|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | 0.00 | 2097720 | 16.004 | 1.00x | 0.0000e+00 | 0.00000 | 1.00000 | 304.17 | 4326197 | 0 |
| int2 | 1.19 | 278808 | 2.127 | 7.52x | 1.2543e-04 | 0.40666 | 0.91360 | 198.98 | 9044944 | 0 |
| int4 | 0.83 | 541008 | 4.128 | 3.88x | 1.0411e-05 | 0.11728 | 0.99310 | 234.11 | 9044944 | 0 |
| additive2 | 55.10 | 270640 | 2.065 | 7.75x | 8.3317e-05 | 0.32955 | 0.94424 | 287.07 | 351448 | 0 |
| additive4 | 138.42 | 541032 | 4.128 | 3.88x | 8.5352e-06 | 0.10492 | 0.99450 | 377.92 | 368088 | 0 |
