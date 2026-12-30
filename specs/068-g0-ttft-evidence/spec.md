# Feature 068 — G0 TTFT/prefill evidence (analytical)

Origin: D-15 G0 not approved; 062 measured batch16 prefill at 2,28 s
(linears only) and 064 decode with head at 1,40 s/tok. Missing is the time to
the first token by prompt size: TTFT ≈ prefill(prompt) +
decode(1), with linear prefill extrapolated from batch16 (quadratic
attention ignored, hence an optimistic floor). Analytical does NOT approve G0.

## AC
- AC-001 TTFT(prompt) = prompt/16 × prefill16 + decode1, table
  16..8192 tokens.
- AC-002 results in benchmarks/results/feature068.{json,md},
  explicit G0 NOT approved.
