# Feature 026 — Plan

- `hpsi/codec.py`: `joint_code_usage_stats(rep)` after
  `code_usage_stats` (023). Joint counting per adjacent pair via
  `np.bincount(a*K+b, minlength=K*K)`; marginals reuse the same
  1-D count as 023. Miller–Madow with occupied bins. No
  change to training/encode/kernel/format.
- `tests/test_joint_code_entropy.py`: known pairs (identical
  stages -> MI = H; independent grid -> MI = 0; single stage
  with no pairs), MM correction in a computable case, chain aggregates,
  invalid type, non-mutation/determinism, benchmark smoke.
- `benchmarks/feature026.py`: adaptation of the 023 protocol at
  1024x1024 + shuffle baseline; report in
  `benchmarks/results/feature026.{json,md}` without touching old
  results.
- `docs/ideas-inventory-2026-12-11.md`: feature update.
