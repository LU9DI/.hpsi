# Feature 066 — G0 decode traffic evidence (analytical)

Origin: D-15 G0 not approved; 062 measured batch1 decode for linears only
(1,30 s/tok), 064 added the head (1,40 s/tok), 065 made resident KV explicit.
Memory traffic per token is missing: batch1 decode re-reads the weights and reads
all of the KV on every token, so bytes/token grows with context and sets a
latency floor from memory bandwidth. Analytical work does NOT approve G0.

## AC
- AC-001 bytes/token = tied weights + KV(ctx); floor s/tok = bytes/bandwidth.
- AC-002 context×bandwidth table in benchmarks/results/feature066.{json,md},
  G0 NOT approved explicit.
