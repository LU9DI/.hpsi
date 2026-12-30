# Feature 014 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` right after
  `refine_additive_pairs` (013), reusing greedy training
  (`train_additive_codebooks` / `_weighted`), greedy encode, beam
  (011), pair (013), the distortion guards `_additive_mse` /
  `_additive_weighted_distortion`, `_check_moments`, and the validation
  pattern of the previous features. No kernel, format, reader,
  or writer touched.
- Phase 1 retains only the baseline's and the best greedy's codebooks
  (greedy representations discarded after measuring); phase 2 evaluates the
  final pipeline on both candidates and returns the best measured.
  Constant `MAX_RESTARTS = 32` as a validation cap (principle 6:
  cap before allocating/training).
- `tests/test_multirestart_training.py`: guard vs baseline (2/4
  stages), strict improvement where a restart wins, `restarts=1`
  identical to the baseline pipeline, weighted never worse in weighted
  distortion, `pair_passes=0`, determinism, kernel vs reference,
  validation, benchmark smoke.
- `benchmarks/feature014.py` (separate folder, B-08 pattern): same
  rate and same synthetic data as 013, one-restart beam+pair baseline
  vs multi-restart 4 (2 and 4 stages), with artifact bytes
  via the container, MSE, held-out error, cumulative encode time, and
  lookup-kernel latency. Run at synthetic test scale
  (512); 4096 remains pending due to cost. I.i.d. synthetic weights ≠
  a real tensor: no real-model claim.
