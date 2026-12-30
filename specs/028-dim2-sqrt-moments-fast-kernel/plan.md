# Feature 028 — Plan

- Codec in `hpsi/codec.py`: `moments_power` in
  `train_scaled_additive`; internal optimizations in
  `_initial_centers`, `train_codebook(_weighted)`,
  `_weighted_labels`, `_nearest_codes`, `encode_codebook`,
  `encode_additive(_weighted)`; new kernels alongside the 027 lookup.
- Benchmark `benchmarks/feature028.py` reuses the forward/BPE/fixture
  from `feature027.py` (import), dim/moments variants and a hybrid
  kernel vs lookup vs INT4 vs dense.
- Tests `tests/test_feature028.py` (unittest, no model).
