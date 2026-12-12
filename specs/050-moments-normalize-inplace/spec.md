# Feature 050 — diagonal_moments normalização in-place

Encode prático (D-15): em `diagonal_moments`, a soma por coluna de cada
chunk alocava um vetor novo e a normalização alocava dois vetores
(`total / n`, `moments / mean`). Agora o buffer de soma é reutilizado
(`chunk.sum(axis=0, out=col_sum)`) e a normalização é in-place sobre
`total`: mesma aritmética, mesma ordem de soma, resultado bit-idêntico.
G0 segue não aprovado.
