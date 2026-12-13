# Feature 075 — G0 Hadamard-rotated KV int4 error (synthetic)

Features 072-074 showed per-token/grouped/outlier-split int4 KV all
stay above rel L2 0.10 on the synthetic outlier tensor. Measure the
rotation alternative: normalized Walsh-Hadamard transform per token
(spreads outlier-channel energy across all coordinates), symmetric
int4 per-token in rotated space, inverse transform. Same synthetic
2048x1024 KV, true bytes/elem unchanged (0.5, rotation is compute,
not storage). Synthetic only; does not approve G0. Real-model KV
error/perplexity remain owed.
