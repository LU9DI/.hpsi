# Feature 008 — Plan

- `hpsi/codec.py`: `_additive_mse` (chunked, encoder-side),
  `refine_additive_joint`, `train_additive_joint`, right after
  `encode_additive`. Reuses `_nearest_codes` and the existing validation;
  no kernel touched.
- `tests/test_joint_additive.py`: monotonicity, rate, determinism,
  kernel vs reference, validation.
- No new benchmark: encoding at 4096 already costs tens of seconds and
  a smoke-scale artifact would be misleading; converge records the
  synthetic measurement at 512x512 with the exact configuration, labeled as
  test scale, not a benchmark.
