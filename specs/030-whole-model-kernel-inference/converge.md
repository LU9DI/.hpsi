# Feature 030 — converge

Inferência inteira do Pythia-410m pelo kernel comprimido, sem
decode denso: encode uma vez p/ artefato fora do Git
(`~/workspace/hpsi/models/pythia-410m-artifacts-030/`, dim2
155,81 MB / INT4 155,71 MB), cada variante em subprocesso com
loader mmap que não copia lineares comprimidas; decode greedy
batch-1 com KV cache (prompt 16, 32 tokens) + prefill 128.
Embeddings/norms/bias/head FP32 nas 3 variantes (denso =
FP32-do-FP16, não FP16 puro). Stats do kernel dim2:
`dense_weight_bytes_materialized == 0`. Smoke: kernel-forward
vs decode-forward dif. máx. 1,9e-7, KV greedy = forward completo.

VM compartilhada com loadavg ~2–3 nas rodadas finais: tempos
absolutos variam entre rodadas; razões na mesma rodada são o
sinal. Baseline (kernel da 029, rodada mais limpa):

| Variante | decode tok/s | prefill tok/s | residente | pico RSS |
|---|---:|---:|---:|---:|
| denso FP32 | 2,62 | 2,6 | 1621 MB | 2347 MB |
| INT4 | 0,79 | 2,5 | 569 MB | 799 MB |
| dim2 momentos^0,5 | 0,97 | 3,8 | 569 MB | 800 MB |

Final (take_along_axis batch-1 m≤1024 + dispatch slab restrito;
rodada com contenção, absolutos menores p/ todos): denso
1,82/1,7, INT4 0,58/2,0, dim2 0,75/3,2 tok/s decode/prefill;
RSS dim2 800 MB, denso 2119 MB. Razões dim2/INT4: decode
1,22×→1,28×, prefill 1,50×→1,59×; dim2 prefill vence até o
denso (1,5–1,8×), decode segue ~2,4–2,7× atrás do denso FP32
neste BLAS lento. Vetorização total do gather foi medida e
revertida (decode 0,97→0,76 tok/s; microbench nas 4 formas em
`hpsi/codec.py`). Slab perdeu p/ lookup nas 4 formas do 410m
batch 2–128; dispatch restrito a m≤512<n.

PPL-128 (primeira passagem do texto; a PPL-512 da 029 inclui
repetições e não é comparável): denso 19,39, INT4 27,61,
dim2 28,02 — amostra pequena, dim2 atrás aqui; qualidade segue
pelo protocolo 512 da 029 (3,84 vs 4,29). Texto gerado coerente
nas 3 variantes (registrado nos JSONs). Encode nesta rodada
332 s dim2 / 97 s INT4 com contenção (029: 248/82 s) — encode
não melhorou, segue gargalo junto de ≥1B e eval maior.

## Veredito

- AC-001: cumprido. O caminho inteiro pelo kernel existe e foi
  medido: mesma memória residente do INT4, decode/prefill mais
  rápidos que INT4, RSS ~2,7× menor que o denso, sem
  materializar linear densa.
- D-15 G0: segue NÃO aprovado. Falta modelo ≥1B, avaliação
  maior e encode rápido; decode batch-1 ainda perde p/ denso
  FP32 em CPU/numpy e 410M não prova modelo pesado local.
- Sem push/PR/merge/release; commit local. Nada deletado, sem
  custo, modelo/artefato fora do Git.
