# Feature 064 — evidência G0 embedding+head (sintético)

Origem: D-15 G0 não aprovado; pacote 062 mediu só lineares das camadas.
Esta fatia adiciona embedding+lm_head do 410m (50304×1024, rep dim2/
group128/stages2 sintética): bytes codificados vs FP16, lm_head batch1
(kernel nativo 036), decode de uma linha de embedding a partir de
codes/codebooks/scales, e totais whole-model combinando 062.
Sintético NÃO aprova G0 nem substitui artefato/perplexidade real.

## AC
- AC-001 linha decodificada confere com reconstrução densa (rel err < 1e-6).
- AC-002 bytes/tempos/RSS e totais em benchmarks/results/feature064.{json,md},
  G0 NÃO aprovado explícito.
