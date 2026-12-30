# Feature 056 — moments normalized underflow

A non-zero calibration column whose moment, after normalizing by the
mean, underflows in float64 (e.g.: `[1e154, 1e-10]` → `[2, 0]`)
silently received weight 0 in `diagonal_moments`. Now it fails
closed with ValueError, as in 055; a genuinely zero column remains
allowed. G0 remains not approved.
