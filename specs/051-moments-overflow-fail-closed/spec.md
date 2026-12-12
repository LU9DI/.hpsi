# Feature 051 — diagonal_moments overflow fail-closed

Entradas finitas podem transbordar float64 ao quadrado (ex.: 1e200):
`diagonal_moments` retornava `[nan, 0.]` silenciosamente. Agora
momentos ou média não-finitos levantam `ValueError` (rescale inputs),
sem mudar aritmética no caminho válido. G0 segue não aprovado.
