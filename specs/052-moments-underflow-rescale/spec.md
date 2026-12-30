# Feature 052 — diagonal_moments underflow rescale

Tiny finite inputs (e.g.: 1e-200) squared become 0 in float64 and
were reported as "all zero". Since the moments are normalized to
mean 1 (scale-invariant), rescale by the peak when
0 < peak < 1e-150; the normal path is bit-identical, overflow remains
fail-closed (051). G0 remains not approved.
