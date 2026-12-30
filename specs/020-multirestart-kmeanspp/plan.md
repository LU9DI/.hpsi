# Feature 020 — Plan

- `hpsi/codec.py`: `init="forgy"` parameter at the end of
  `train_additive_multirestart` (positionally compatible), validated
  with `_check_init` before training and forwarded in the internal
  `train()` helper to `train_additive_codebooks` /
  `train_additive_codebooks_weighted`. Default = 014 bit for bit.
- `tests/test_multirestart_kmeanspp.py`: default identical to explicit
  Forgy, `restarts=1` k-means++ identical to the manual pipeline,
  guard vs 1 restart with the same init, determinism/difference,
  weighted with guard, validation, benchmark smoke.
- `benchmarks/feature020.py`: 2/4-stage ladder, multi-restart 4
  Forgy vs 4 k-means++ vs 2 k-means++, report in
  `benchmarks/results/feature020.{json,md}` without touching old
  results.
