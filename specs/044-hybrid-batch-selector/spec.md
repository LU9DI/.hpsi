# Feature 044 — seletor híbrido por batch (decode native / prefill dense)
Origem: converge 043 — native vence decode batch1, dense vence
prefill16 e batch 8/64 (041); faltava implementar+medir o seletor.
## Escopo
- `benchmarks/feature044.py`: choose(batch<=1)=native C 036,
  batch>1=dense-chunk 041 (threshold parametrizável; crossover
  batch 2-7 não medido). Whole-model 410m 033, prompt 16, 8 tokens
  greedy, 2 rounds interleaved: native vs dense vs hybrid,
  prefill/decode/total. Sem kernel/formato novos.
## AC
- AC-001 tokens greedy idênticos nas 3 variantes.
- AC-002 total honesto same-run; hybrid deve ficar <= melhor
  variante pura. G0 NÃO aprovado por esta feature.
