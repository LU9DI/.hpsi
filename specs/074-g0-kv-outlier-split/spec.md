# Feature 074 — G0 outlier-split KV error (synthetic)

Feature073 showed grouped int4 does not rescue the synthetic KV
tensor because outlier channels dominate their groups. Measure the
outlier-split alternative: top 1%/2%/4% channels by max abs kept in
FP16, the rest int4 per-token, with true bytes/elem, on the same
synthetic 2048x1024 KV. Synthetic only; does not approve G0.
Real-model KV error/perplexity remain owed.
