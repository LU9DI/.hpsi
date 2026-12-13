# Feature 070 — G0 weights-budget solver

Invert feature069: max encoded-weights footprint fitting a resident
budget minus KV cache at a required context (512/768/1024 MB,
ctx1024/2048/4096, FP16 and int8 KV), and whether the current
359 MB tied encoding fits. Analytic/synthetic only; does NOT approve
G0. Real artifact, perplexity and G0-09 remain owed.
