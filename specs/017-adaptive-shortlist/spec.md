# Feature 017 — Adaptive shortlist in triple refinement

Origin: open item named in the Feature 015 converge
("adaptive shortlist"). The fixed triple (015) spends the same number
of candidates on every subvector; subvectors already well approximated have
little to gain from a wide shortlist, and those with large residuals are the ones
that still buy MSE. Reallocating the same average candidate
budget to the highest-residual quartile should yield more
distortion per candidate — a hypothesis to measure, not assumed. No
real fixture (D-15 G0 remains blocked; no synthetic fixture
replaces that gate), no format change, no D1–D5 decision
(Feature 007 untouched) and no lineage decision: same
`AdditiveRepresentation`, same stages/K/dim and bytes; kernels do not
change. The default remains the fixed 015 behavior.

## Requirements

- FR-001: `refine_additive_triples(..., adaptive=True)` treats
  `shortlist` as an average budget: per triple visit, the exact quartile
  of subvectors with the highest current residual distortion
  (weighted with `moments`, 009) uses a wide shortlist and the rest a
  narrow shortlist (`shortlist-2`), sized so the average number of
  candidates per subvector never exceeds `(shortlist+1)**3`
  (incumbent included). `shortlist=8` → 11/6 (average 689 ≤ 729);
  `shortlist=6` → 7/4 (average 222 ≤ 343); `shortlist=1` degenerates
  to the fixed case. Incumbent always a candidate; centers untouched.
- FR-002 (guard): identical to 015 — a pass is only accepted if the measured
  distortion does not worsen; the result is never worse than the input; a tie
  ends it. Adaptive is not guaranteed better than the fixed case at the same
  budget: that is a measured result (FR-006), not an invariant.
- FR-003: Rate unchanged; kernels consume it without change.
  `adaptive=False` (default) reproduces 015 exactly.
- FR-004: Deterministic (no RNG; quartile by argpartition over
  residual distortion, ties by index order). Validation:
  `adaptive` must be `bool`; other 015 validations intact.
  `stages < 3` returns `rep` unchanged.
- FR-005 (disclosed cost): encoder-only. Average candidates per
  subvector ≤ fixed case at the same `shortlist`; the score buffer is
  bounded by the wide tier (adaptive chunk ~4M elements). The
  cost of sorting the residual per visit is `O(m*n/dim)`.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature017.py`, same rate, beam+pair vs +fixed triple
  8 vs +adaptive triple 8 (same budget) vs +adaptive triple
  6 (smaller budget), 3 and 4 stages. No real-tensor claim.

## Clarifications

- It does not compose new training or refit centers; it is candidate
  allocation within the 015 code refinement.
- 4-opt and beam-joint per restart remain open (converge 015).
