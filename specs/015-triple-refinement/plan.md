# Feature 015 — Plan

- `hpsi/codec.py`: `refine_additive_triples` right after
  `refine_additive_pairs` (013), reusing validation, the
  `_additive_mse`/`_additive_weighted_distortion` distortions, and the
  chunk discipline; triple score via the residual after two candidates and the inner
  product with the third (without materializing summed candidates).
- `tests/test_triple_refinement.py`: guard vs beam+pair (3/4
  stages), strict improvement where the prototype measured it, `stages<3`
  unchanged, weighted, determinism, kernel vs reference,
  validation, benchmark smoke.
- `benchmarks/feature015.py`: 3/4-stage ladder beam+pair vs
  +pair2 vs +triple (shortlist 8), report in
  `benchmarks/results/feature015.{json,md}` without touching old
  results.
