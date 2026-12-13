# Feature 069 — G0 memory-budget solver

Invert feature065: max context fitting tied encoded weights + KV
cache in a resident-memory budget (512/768/1024/2048 MB, FP16 and
int8 KV). Analytic/synthetic only; does NOT approve G0. Real
artifact, perplexity and G0-09 remain owed.
