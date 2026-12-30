# Feature 021 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` accepts
  `init="mixed"` in addition to `"forgy"`/`"kmeans++"` (its own validation
  before training; the trainers' `_check_init` does not change, so
  `"mixed"` remains invalid outside multi-restart). Internal helper
  `train(seed, init)` receives the restart init: even Forgy, odd
  k-means++ in mixed; single init in the other cases (020 bit for bit).
  The mixed baseline (restart 0) is Forgy, preserving the guard.
- `tests/test_mixed_init_multirestart.py`: mixed `restarts=1`
  identical to the 1-restart Forgy pipeline, guard vs Forgy,
  determinism, weighted with guard, validation (incl. `"mixed"`
  rejected in the simple trainer), benchmark smoke.
- `benchmarks/feature021.py`: 2/4-stage ladder, multi-restart 4
  Forgy vs 4 k-means++ vs 4 mixed vs 2 mixed, report in
  `benchmarks/results/feature021.{json,md}` without touching old
  results.
- `docs/ideas-inventory-2026-12-11.md`: feature update.
