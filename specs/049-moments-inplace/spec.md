# Feature 049 — diagonal_moments sem cópia extra do quadrado

Encode prático (D-15): em `diagonal_moments`, o chunk float64 era
copiado de novo por `chunk ** 2`. Agora o quadrado é in-place
(`np.multiply(chunk, chunk, out=chunk)`) sobre a cópia float64 já
feita pela conversão de dtype: mesma aritmética, mesma ordem de
soma, resultado bit-idêntico, uma alocação a menos por chunk.
G0 segue não aprovado.
