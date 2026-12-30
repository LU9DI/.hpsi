# Feature 011 — Plan

- `hpsi/codec.py`: `encode_additive_beam` right after
  `encode_additive_weighted`, reusing `_check_weight_matrix`,
  `_check_fp16`, `_check_codebook`, `_check_moments`,
  `_nearest_codes`, `_weighted_labels`, and the distortion guards
  `_additive_mse` / `_additive_weighted_distortion` (the latter
  defined later in the module; resolved at call time, as
  `refine_additive_joint` already does with `encode_additive`). No
  kernel, format, reader, or writer touched.
- Vectorized expansion per subvector chunk: chunk sized
  for ~4M fp32 elements in the score buffer `(chunk, beam, K)`,
  with a floor of 1 subvector; ceiling `beam_width <= 1024` validated before
  allocating. Scores via the quadratic expansion
  `sum a r^2 - 2 (a r) C^T + a (C^2)^T` (same as
  `_nearest_codes`/`_weighted_labels`), without materializing candidates
  `(beam, K, dim)`.
- Pruning via `np.argpartition` over `beam*K` flattened candidates in
  (parent, code) order + sorting the survivors by
  (error, parent, code). A full stable sort was measured and
  dominated encode time (~6x the partition cost in the score
  buffer); an exact tie at the boundary swaps survivors of equal
  distortion, disclosed in the spec.
- Coordinate refinement identical to `encode_additive`
  (weighted if `moments`), followed by the FR-003 guard against the
  corresponding greedy encoding.
- `tests/test_beam_additive.py`: monotonicity vs greedy (2/4
  stages), same rate, `beam_width=1` ≈ greedy, weighted never
  worse in weighted distortion, determinism, kernel vs reference,
  validation.
- No new benchmark in `benchmarks/`: as in Feature 008, a
  smoke-scale artifact would be misleading and 4096 costs too much on this
  VM; the converge records a synthetic measurement at test scale with
  the exact configuration, labeled as such (constitution, principle 3).
