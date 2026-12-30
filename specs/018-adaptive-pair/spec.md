# Feature 018 — Adaptive shortlist in pair refinement

Origin: an open item named in Feature 017's converge ("adaptive
tiers in the pair as well (013)"). 017 showed that reallocating the
same mean candidate budget to the highest-residual quartile
pays off more in the triple; the fixed pair (013, shortlist 16) spends the same
on every subvector. A hypothesis to measure, not assumed. No real fixture
(D-15 G0 remains blocked; no synthetic fixture substitutes for
that gate), no format change, no D1–D5 decision (Feature 007
untouched), and no lineage decision: same
`AdditiveRepresentation`, same stages/K/dim and bytes; kernels do not
change. The default remains 013's fixed behavior.

## Requirements

- FR-001: `refine_additive_pairs(..., adaptive=True)` treats
  `shortlist` as a mean budget: per pair visit, the exact quartile
  of subvectors with the highest current residual distortion
  (weighted with `moments`, 009) uses a wide shortlist and the rest a
  narrow shortlist (`shortlist - max(2, shortlist//4)`),
  sized so the mean candidates per subvector never
  exceeds `(shortlist+1)**2` (incumbent included).
  `shortlist=16` → 24/12 (mean 283 ≤ 289); `shortlist=12` → 18/9
  (mean 165 ≤ 169); `shortlist=1` degenerates to fixed.
  Incumbent always a candidate; centers untouched.
- FR-002 (guard): identical to 013 — a pass is only accepted if the measured
  distortion does not worsen; the result is never worse than the input; a tie
  ends it. Adaptive is not guaranteed better than fixed at the same
  budget: that is a measured result (FR-006), not an invariant.
- FR-003: Rate unchanged; kernels consume it unchanged.
  `adaptive=False` (default) reproduces 013 exactly.
- FR-004: Deterministic (no RNG; quartile via argpartition over
  residual distortion, ties by index order). Validation:
  `adaptive` must be `bool`; 013's other validations intact.
  `stages < 2` returns `rep` unchanged.
- FR-005 (disclosed cost): encoder-only. Mean candidates per
  subvector ≤ fixed at the same `shortlist`; the score buffer is
  bounded by the wide tier (adaptive chunk ~4M elements). The
  cost of sorting the residual per visit is `O(m*n/dim)`.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature018.py`, same rate, beam vs +fixed pair 16 vs
  +adaptive pair 16 (same budget) vs +adaptive pair 12
  (smaller budget), 3 and 4 stages. No real-tensor claim.

## Clarifications

- It does not compose new training or refit centers; it is candidate
  allocation within 013's code refinement, mirroring
  017 in the triple.
- 4-opt and beam-joint by restart remain open (converge 017).
