# Feature 075 results (Hadamard-rotated KV int4, synthetic)

Normalized Hadamard rotation per token, int4 in rotated space, synthetic 2048x1024 KV with 1% outlier channels. Synthetic only; does NOT approve G0.

- per_token_int4: rel L2 0.1529, cosine 0.988495, 0.5000 B/elem
- outlier_split_int4_keep2pct: rel L2 0.1055, cosine 0.994482, 0.5300 B/elem
- hadamard_int4: rel L2 0.1503, cosine 0.988889, 0.5000 B/elem
- hadamard_int8: rel L2 0.0083, cosine 0.999966, 1.0000 B/elem
- per_token_int8: rel L2 0.0084, cosine 0.999965, 1.0000 B/elem
