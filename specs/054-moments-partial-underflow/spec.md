# Feature 054 — moments partial underflow

Um momento positivo isolado (ex.: `[1.0, 1e-320]`) virava 0 no cast
para float32 dentro de `_check_moments`, descartando silenciosamente o
peso da coluna mesmo com as demais sobrevivendo. Agora falha fechado
com ValueError, como no 053. G0 segue não aprovado.
