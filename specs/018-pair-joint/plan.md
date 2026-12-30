# Feature 018 — Plan

- `hpsi/codec.py`: `refine_additive_pair_joint` right after
  `refine_additive_triple_joint` (016), reusing validation,
  the `_additive_mse`/`_additive_weighted_distortion` distortions,
  `_refit_additive_centers` (012), the pair (013) and, with 1 stage,
  `encode_additive`/`encode_additive_weighted` — without duplicating search
  or refitting.
- `tests/test_pair_joint.py`: guard vs best pipeline
  (beam-joint+pair) and vs input at 1/2 stages, strict improvement,
  extra passes never worse, weighted, determinism, kernel vs
  reference, validation, benchmark smoke.
- `benchmarks/feature018.py`: 1/2-stage ladder beam+pair vs
  beam-joint+pair vs +pair-joint (1/2 passes) vs +joint 008,
  report in `benchmarks/results/feature018.{json,md}` without touching
  old results.
