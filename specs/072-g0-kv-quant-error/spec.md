# Feature 072 — G0 KV-quantization error (synthetic)

Feature071 forces int8 KV at 512 MB/ctx2048. Measure symmetric
per-token and per-channel int8/int4 quantization error (rel L2,
cosine) on synthetic 2048x1024 KV with 1% outlier channels.
Synthetic only; does not approve G0. Real-model KV error and
perplexity impact remain owed with the real artifact.
