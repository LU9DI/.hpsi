# Feature 056 — moments normalized underflow

Coluna de calibração não-zero cujo momento, após normalizar pela
média, underflow em float64 (ex.: `[1e154, 1e-10]` → `[2, 0]`)
recebia peso 0 silenciosamente em `diagonal_moments`. Agora falha
fechado com ValueError, como no 055; coluna genuinamente zero segue
permitida. G0 segue não aprovado.
