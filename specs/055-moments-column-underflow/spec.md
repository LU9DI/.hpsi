# Feature 055 — moments column underflow

A non-zero calibration column whose square underflows in float64
(e.g. `1e-200` next to `1.0`) silently received moment 0 in
`diagonal_moments`, discarding the column's weight. It now fails closed
with ValueError, as in 054; a genuinely zero column remains allowed.
G0 remains not approved.
