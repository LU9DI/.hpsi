# Feature 023 — Plan

- `hpsi/codec.py`: `code_usage_stats(rep)` after `error_metrics`
  (metrics section). Normalizes the three representations into a
  list of (stage codes, K) — additive per stage,
  codebook/scaled as a single stage — revalidates via `_validate()`
  and counts with `np.bincount(..., minlength=K)`. Entropy in float64
  over the probabilities of the used centers; aggregates in bits/weight
  using `rep.dim`. No change to training/encode/kernel.
- `tests/test_code_usage_entropy.py`: known distributions
  (uniform = log2 K, single code = 0, 50/25/25 = 1,5 bits),
  dead centers, additive aggregates, the three representations,
  invalid type, non-mutation/determinism, benchmark smoke test.
- `benchmarks/feature023.py`: greedy k-means++ + beam at 2/4 stages,
  report in `benchmarks/results/feature023.{json,md}` without touching
  old results.
- `docs/ideas-inventory-2026-12-11.md`: feature update.
