# Feature 040 — kernel nativo em tiles de batch (prefill)
Origem: converge 036 — kernel nativo por linha perde para numpy em
batch>=8 (0,19–1,12x); prefill/prompt segue no caminho numpy lento.
Decode batch1 já usa nativo (2,3x whole-model), sem tocar.
## Escopo
- `sa_kernel_tiled` em `native/scaled_additive.c`: 8 linhas por tile,
  cada código carregado 1x por tile, tabela só do tile (cache),
  construção da tabela e loop de linhas em OpenMP. Mesma assinatura.
- `benchmarks/feature040.py`: artefato real 410m (033), shapes únicos,
  batch 1/8/64, tiled vs nativo por linha vs numpy, erro relativo.
- Sem formato/taxa novos, sem custo/deps. Pesquisa/bench, nada deletado.
## AC
- AC-001 erro relativo vs numpy < 1e-5 (incl. bordas de tile 9/17).
- AC-002 speedup honesto same-run em batch 8/64; se não ganhar do
  numpy, declarar e não adotar.
- G0 NÃO aprovado por esta feature.
