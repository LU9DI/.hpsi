# Feature 012 — Plan

- `hpsi/codec.py`: `refine_additive_beam_joint` and
  `train_additive_beam_joint` right after `train_additive_joint`,
  reusing `encode_additive_beam` (011), the distortion guards
  `_additive_mse` / `_additive_weighted_distortion`, `_check_moments`
  and the validation pattern of `refine_additive_joint` (008). No
  kernel, format, reader or writer touched.
- Center refit in a private helper
  `_refit_additive_centers(w, rep, moments)`: sequential per stage
  (new centers from previous stages already enter the approximation),
  mean/weighted mean over the current codes, an empty cluster or a
  zero-weight coordinate keeps the center. Unlike 008, codes are NOT
  reassigned stage by stage here — what reassigns is the beam over all
  stages at once, which is the point of the feature.
- FR-002 guards with early stopping: a candidate without strict
  improvement ends the alternation (the next pass would start from the
  same point and reproduce the candidate). This also bounds the real
  cost when the alternation saturates before `passes`.
- `tests/test_beam_joint_additive.py`: monotonicity vs input and vs
  pure beam (2/4 stages), strict improvement, increasing passes never
  worsen, weighted never worse in weighted distortion, determinism,
  kernel vs reference, end-to-end `train_additive_beam_joint`
  (plain and weighted), validation.
- `benchmarks/feature012.py` (separate experiments folder, B-08
  pattern from 008): compares, at the same rate and on the same
  synthetic data, greedy (003), joint (008), beam (011), beam over
  joint codebooks (008→011) and beam-joint (012, 2 and 4 stages), with
  artifact bytes via container, weight MSE, held-out error, encode time
  and lookup-kernel latency. Run at synthetic test scale
  (512) in this round — labeled as such in the report and in the
  converge; 4096 remains pending due to encode cost (T006). Synthetic
  i.i.d. weights ≠ real tensor: no real-model claim.
