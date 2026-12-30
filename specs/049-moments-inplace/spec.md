# Feature 049 — diagonal_moments without an extra copy of the square

Practical encode (D-15): in `diagonal_moments`, the float64 chunk was
copied again by `chunk ** 2`. Now the square is in-place
(`np.multiply(chunk, chunk, out=chunk)`) on the float64 copy already
made by the dtype conversion: same arithmetic, same summation
order, bit-identical result, one less allocation per chunk.
G0 remains not approved.
