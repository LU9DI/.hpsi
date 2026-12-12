# Feature 029 — converge

Modelo: EleutherAI/pythia-410m-deduped (Apache-2.0 via API do HF),
`model.safetensors` 911.373.632 bytes, SHA-256
`e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae`,
405.334.208 parâmetros, fora do Git
(`~/workspace/hpsi/models/pythia-410m-deduped/`). Protocolo igual
ao da 028: cal 512 / eval 512 tokens, textos distintos, lineares
das 24 camadas (301.989.888 pesos) quantizadas, resto intacto.

| Variante | PPL | NLL | bpw real | artefato | encode |
|---|---:|---:|---:|---:|---:|
| FP16 | 3,273 | 1,1858 | — | — | — |
| INT4 g128 | 4,285 | 1,4551 | 4,125 | 155,71 MB | 81,8 s |
| dim2 momentos^0,5 | 3,842 | 1,3461 | 4,128 | 155,81 MB | 247,6 s |

Total do modelo (lineares comprimidos + resto FP16): 362,5 MB
contra 911,4 MB do arquivo FP16. MSE de peso parecido
(1,02e-5 vs 0,97e-5) — a vantagem é de saída, não de peso.
Pico de RSS do processo de medição: 3.558 MB (pesos FP32 +
decode denso para medir qualidade; não é o runtime do kernel).

Kernel batch-1 nas formas reais (híbrido vs INT4, pico tracemalloc):
3072×1024: 7,05 vs 10,50 ms (0,17 vs 4,47 MB);
1024×1024: 4,55 vs 3,64 ms (0,06 vs 4,46 MB);
4096×1024: 8,51 vs 14,70 ms (0,22 vs 4,47 MB);
1024×4096: 17,68 vs 13,64 ms (0,16 vs 17,83 MB).
Batch 64 em 3072×1024: 86,9 vs 221,0 ms. FP32 denso ainda vence
batch-1 nas 4 formas (1,05–4,49 ms) neste BLAS de referência
lento (~2,5 GFLOPS medidos); tempos absolutos são do ambiente,
a comparação relativa e os picos são o sinal.

## Veredito

- AC-001: cumprido. Em modelo 5,8× maior que o 70m, dim2
  momentos^0,5 segue vencendo o INT4 na mesma taxa
  (PPL 3,84 vs 4,29; gap para FP16 cai de +31% do INT4 para
  +17%), com bpw praticamente igual (+0,003) e pico de kernel
  20–110× menor; perde em encode (3,0× o INT4) e em 2/4 formas
  batch-1, e o denso FP32 segue mais rápido em batch-1 aqui.
- D-15 G0: segue NÃO aprovado. 410M/512 tokens é evidência
  intermediária consistente com o 70m, não prova de rodar modelo
  pesado localmente com custo muito baixo: falta modelo ≥1B,
  avaliação maior, runtime de inferência inteiro pelo kernel
  (sem decode denso) e encode mais rápido.
- Sem push/PR/merge nesta rodada (instrução expressa); branch
  local `feat/029-pythia410m-evidence`. Nada deletado, sem custo.
