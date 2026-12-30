# Feature 067 — G0 batch amortization evidence (analytical)

Origin: D-15 G0 not approved; 066 showed batch1 decode
compute-bound with a bandwidth floor from bytes/token. What is missing is how much
batching amortizes reading the weights: in a decode step with batch B
the weights are read once for B tokens, but each sequence's KV
is still read in full, so bytes/token = weights/B + KV(ctx) and the
gain saturates when KV dominates. Analytical work does NOT approve G0.

## AC
- AC-001 bytes/token(batch, ctx) = tied weights/batch + KV(ctx);
  crossover batch where weights/batch = KV(ctx).
- AC-002 context×batch table in
  benchmarks/results/feature067.{json,md}, G0 NOT approved explicit.
