# Feature 065 — G0 KV-cache/context evidence (analytical)

Origin: D-15 G0 not approved; package 062–064 measured encoded weights,
encode, decode, and embedding/head, but not the resident KV cache, which
grows with context (410m: 24 layers × 1024 hidden, FP16 K+V =
98.304 bytes/token; ctx 2048 ≈ 201 MB, ctx 8192 ≈ 805 MB, more than
the 359 MB of tied weights). This slice makes the per-context term explicit,
FP16 and int8, without implementing or claiming KV quantization.
Analytical work does NOT approve G0 or replace a real artifact/perplexity.

## AC
- AC-001 KV bytes/token and per context check against 2×layers×ctx×hidden×bytes.
- AC-002 resident (tied weights + KV) in benchmarks/results/feature065.{json,md},
  G0 NOT approved explicitly.
