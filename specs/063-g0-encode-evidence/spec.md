# Feature 063 — evidência G0 de encode prático (sintético)

Origem: D-15 G0 não aprovado; pacote 062 mediu decode/prefill/bytes/RSS
sem encode. Esta fatia mede o encode real do stack (train_scaled_additive
dim2/group128/stages2, moments^0.5 de calibração sintética) nas três
formas distintas do 410m e extrapola para 24 camadas (96×1024²,
24×4096×1024, 24×1024×4096), com erro relativo de reconstrução e RSS.
Sintético NÃO aprova G0 nem substitui artefato/perplexidade real.

## AC
- AC-001 encode de cada forma completa e rel err < 0.2 (sintético gaussiano).
- AC-002 tempos por forma, extrapolação whole-model e RSS em
  benchmarks/results/feature063.{json,md}, G0 NÃO aprovado explícito.
