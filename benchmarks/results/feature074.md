# Feature 074 results (outlier-split KV, synthetic)

Outlier channels kept FP16, rest int4 per-token, synthetic 2048x1024 KV with 1% outlier channels. Synthetic only; does NOT approve G0.

- per_token_int4: rel L2 0.1529, cosine 0.988495, 0.5000 B/elem
- outlier_split_int4_keep1pct: rel L2 0.1063, cosine 0.994392, 0.5150 B/elem
- outlier_split_int4_keep2pct: rel L2 0.1055, cosine 0.994482, 0.5300 B/elem
- outlier_split_int4_keep4pct: rel L2 0.1039, cosine 0.994648, 0.5600 B/elem
