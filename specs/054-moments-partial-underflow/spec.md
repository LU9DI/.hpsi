# Feature 054 — moments partial underflow

An isolated positive moment (e.g.: `[1.0, 1e-320]`) became 0 in the cast
to float32 inside `_check_moments`, silently discarding the
column's weight even with the others surviving. It now fails closed
with ValueError, as in 053. G0 remains not approved.
