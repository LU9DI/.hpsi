# Feature 017 — Plan

- `hpsi/codec.py`: `adaptive` parameter in
  `refine_additive_triples` (015); tiers 11/6 for budget 8
  sized by the candidate average; chunk loop per tier
  reusing 015's score/guard/chunk. Default `False` = exact 015.
- `tests/test_adaptive_shortlist.py`: guard vs beam+pair (3/4
  stages), strict improvement, adaptive ≥ fixed in gain on the test
  fixture, weighted, determinism, `stages<3`,
  `adaptive` validation, benchmark smoke.
- `benchmarks/feature017.py`: 3/4-stage ladder beam+pair vs
  fixed triple 8 vs adaptive 8 vs adaptive 6, report in
  `benchmarks/results/feature017.{json,md}` without touching old
  results.
