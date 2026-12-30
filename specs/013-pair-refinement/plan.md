# Feature 013 — Plan

- `hpsi/codec.py`: `refine_additive_pairs` right after
  `train_additive_beam_joint`, reusing the distortion guards
  `_additive_mse` / `_additive_weighted_distortion`, `_check_moments`
  and the validation pattern of `refine_additive_beam_joint` (012).
  No kernel, format, reader or writer touched.
- Pair step in subvector chunks with a bounded score buffer
  (~4M fp32): chunk = `min(8192, 4M // max(K, (shortlist+1)^2))`.
  Shortlist by `argpartition` of the individual distances (same
  discipline as 011), sorted indices, current code appended
  last. Pair score by the expansion
  `sum a (resid_i - B_j)^2 = sum a resid_i^2 - 2 (a resid_i) B_j^T +
  sum a B_j^2`, with `a = 1` without moments; no
  `(shortlist, shortlist, dim)` tensor per subvector beyond the chunk.
- Measured guard per pass (FR-002): the pass candidate is compared to the
  current best; with no improvement (or a worsening from fp32 rounding of the
  score), stop and return the best. This also bounds the cost when
  2-opt saturates.
- `tests/test_pair_refinement.py`: monotonicity vs greedy/beam/
  beam-joint (2/4 stages), strict improvement, increasing passes and shortlist
  never worse, weighted never worse in weighted
  distortion, determinism, kernel vs reference, 1 stage,
  validation, benchmark smoke.
- `benchmarks/feature013.py` (separate folder, B-08 pattern): same
  rate and same synthetic data as 012, ladder beam -> beam+pair and
  beam-joint -> beam-joint+pair (2 and 4 stages), with artifact
  bytes via container, MSE, held-out error, cumulative encode
  time and lookup-kernel latency. Run at synthetic test
  scale (512); 4096 remains pending due to cost (T006). Synthetic
  i.i.d. weights ≠ real tensor: no real-model claim.
