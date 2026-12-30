# Feature 058 — error_metrics overflow

Huge finite orthogonal vectors (1e308) overflowed the norms
to inf; cosine NaN was clamped to 1.0, a false perfect score.
`error_metrics` now scales by the peak before the norms
(relative_l2/cosine are scale-invariant; max_abs rescales).
G0 remains not approved.
