# Feature 053 — moments float32 range

Momentos float64 finitos extremos (1e-320 / 1e300) viravam all-zero ou
inf no cast para float32 dentro de `_check_moments`, silenciosamente.
Agora falha fechado com ValueError. G0 segue não aprovado.
