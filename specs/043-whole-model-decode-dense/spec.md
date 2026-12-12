# Feature 043 — decode whole-model batch1: dense vs native vs numpy
Origem: converge 042 — adotar dense no prefill; decode batch1
ainda sem confirmação whole-model (036/041 só por shape).
## Escopo
- `benchmarks/feature043.py`: greedy_decode (030, KV cache),
  prompt 16, 8 tokens gerados, 96 lineares, artefato real 410m
  (033), 2 rounds interleaved. Variantes: numpy lookup, native
  C 036, dense-chunk 041. Prefill reportado separado, fora do
  decode_s. Sem kernel/formato novos; modelo fora do Git.
## AC
- AC-001 tokens greedy idênticos nas 3 variantes.
- AC-002 decode tok/s honesto same-run por variante; declarar
  vencedor p/ batch1 e se dense deve ficar só no prefill.
  G0 NÃO aprovado por esta feature.
