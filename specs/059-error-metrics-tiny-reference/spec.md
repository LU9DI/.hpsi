# Feature 059 — error_metrics tiny reference

Escalar y e ref pelo pico conjunto underflowava uma referência
minúscula não-zero (1e-320) ao lado de y enorme (1e308) para zero
exato, levantando "zero reference" para métrica definida. Cosine
agora escala cada vetor pelo próprio pico e relative_l2 pelo pico
da referência. G0 segue não aprovado.
