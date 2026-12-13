# Feature 055 — moments column underflow

Coluna de calibração não-zero cujo quadrado underflow em float64
(ex.: `1e-200` ao lado de `1.0`) recebia momento 0 silenciosamente em
`diagonal_moments`, descartando o peso da coluna. Agora falha fechado
com ValueError, como no 054; coluna genuinamente zero segue permitida.
G0 segue não aprovado.
