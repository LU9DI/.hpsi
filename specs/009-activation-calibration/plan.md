# Feature 009 — Plan

- `hpsi/codec.py`: `diagonal_moments`, `_check_moments`,
  `_weighted_labels`, `train_codebook_weighted`,
  `encode_codebook_weighted`, after `encode_codebook`. Same
  seeding/sampling as `train_codebook` for comparability.
  Assignment in chunks; weighted distortion via
  `sum a x^2 - 2 (a x) C^T + a (C^2)^T`.
- `tests/test_activation_calibration.py`: synthetic held-out gain,
  uniform moments, determinism, validation, same rate/kernel.
- No new benchmark or artifact: measurement at test scale in the
  converge, labeled synthetic.
