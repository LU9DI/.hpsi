# Feature 019 — Plan

- `hpsi/codec.py`: `_initial_centers` helper (current exact Forgy /
  k-means++ with optionally weighted distortion) + `_check_init`;
  `init="forgy"` parameter in `train_codebook`,
  `train_codebook_weighted`, `train_additive_codebooks`,
  `train_additive_codebooks_weighted`. Default = current behavior
  bit for bit (same RNG call order in Forgy).
- `tests/test_kmeanspp_init.py`: default identical to explicit
  Forgy, k-means++ determinism, improvement on the reduced 512/4-stage
  fixture, weighted finite/deterministic, degenerate
  sample, validation, benchmark smoke test.
- `benchmarks/feature019.py`: 2/4-stage beam+pair ladder,
  Forgy training 10 iterations vs k-means++ 10 vs k-means++ 5,
  report in `benchmarks/results/feature019.{json,md}` without touching
  old results.
