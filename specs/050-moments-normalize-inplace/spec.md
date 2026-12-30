# Feature 050 — diagonal_moments in-place normalization

Practical encode (D-15): in `diagonal_moments`, each chunk's per-column
sum allocated a new vector and the normalization allocated two vectors
(`total / n`, `moments / mean`). Now the sum buffer is reused
(`chunk.sum(axis=0, out=col_sum)`) and the normalization is in-place over
`total`: same arithmetic, same summation order, bit-identical result.
G0 remains not approved.
