# Feature 073 results (grouped-int4 KV, synthetic)

Grouped int4 vs per-token int4 on synthetic 2048x1024 KV with 1% outlier channels. Synthetic only; does NOT approve G0.

- per_token_int4: rel L2 0.1529, cosine 0.988495, 0.5000 B/elem incl. scales
- grouped_int4_g128: rel L2 0.2809, cosine 0.961793, 0.5156 B/elem incl. scales
- grouped_int4_g64: rel L2 0.2148, cosine 0.977406, 0.5312 B/elem incl. scales
- grouped_int4_g32: rel L2 0.1599, cosine 0.987378, 0.5625 B/elem incl. scales
