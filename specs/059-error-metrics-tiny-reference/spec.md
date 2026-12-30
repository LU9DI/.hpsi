# Feature 059 — error_metrics tiny reference

Scaling y and ref by the joint peak underflowed a tiny
non-zero reference (1e-320) next to a huge y (1e308) to exact
zero, raising "zero reference" for a defined metric. Cosine
now scales each vector by its own peak and relative_l2 by the
reference peak. G0 remains not approved.
