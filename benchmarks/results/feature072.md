# Feature 072 results (G0 KV-quantization error, synthetic)

Symmetric KV quantization error on synthetic 2048x1024 K/V with 1% outlier channels. Synthetic only; does NOT approve G0.

- int8 per_token: rel L2 0.0084, cosine 0.999965
- int8 per_channel: rel L2 0.0317, cosine 0.999497
- int4 per_token: rel L2 0.1529, cosine 0.988495
- int4 per_channel: rel L2 0.5241, cosine 0.869851
