# Feature 018 — Plan

- `hpsi/codec.py`: `adaptive` parameter in
  `refine_additive_pairs` (013); tiers 24/12 for budget 16
  sized by the average number of candidates; per-tier chunk loop
  reusing 013 score/guard/chunk. Default `False` = exact 013.
- `tests/test_adaptive_pair.py`: guard vs beam (3/4 stages),
  strict improvement, adaptive ≥ fixed in gain on the test fixture,
  budget 12, weighted, determinism, `stages<2`, `adaptive`
  validation, benchmark smoke.
- `benchmarks/feature018.py`: 3/4-stage ladder beam vs fixed pair
  16 vs adaptive 16 vs adaptive 12, report in
  `benchmarks/results/feature018.{json,md}` without touching old
  results.
