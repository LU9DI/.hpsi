# Feature 028 — fechar o gap a 4 bits: dim 2, momentos^0,5, encode/kernel rápidos

Origem: Feature 027 deixou o aditivo escalado+calibração (dim 8,
4 estágios) em PPL 11,24 contra INT4 8,79 (FP16 5,05), bpw 4,292
contra 4,125, encode ~271 s contra ~3,9 s e batch-1 25,9 ms contra
3,7 ms (512x2048). D-15 G0 segue NÃO aprovado.

## Diagnóstico (triagem em 8 tensores reais, camadas 0 e 5)

Erro de saída relativo médio `||(Ŵ-W)Xᵀ||²/||WXᵀ||²` nas ativações
de calibração, mesma taxa nominal de 4 bits/peso:

| Variante | bpw | relout médio | pior tensor |
|---|---:|---:|---:|
| INT4 grupo 128 | 4,125 | 0,00571 | 0,01063 |
| dim 8, 4 estágios, momentos | 4,292 | 0,00406 | 0,00700 |
| dim 4, 2 estágios, momentos | 4,167 | 0,00322 | 0,00565 |
| dim 2, 1 estágio, momentos | 4,135 | 0,00230 | 0,00425 |
| dim 4, 2 estágios, momentos^0,5 | 4,167 | 0,00274 | 0,00509 |
| dim 2, 1 estágio, momentos^0,5 | 4,135 | 0,00227 | 0,00435 |

Causas: (1) subvetor dim 8 com 4 estágios gasta codebook
(0,167 bpw) e aproxima pior que dim 2/1 estágio na mesma taxa —
MSE de peso já era pior que INT4 nos tensores da camada 0;
(2) momentos diagonais crus têm max/média de dezenas a centenas e
capturam o treino/normalização; a raiz quadrada suaviza sem
descartar a calibração; (3) encode pagava refinamento identidade
(1 estágio), `np.add.at`, `rng.choice(p=...)` por centro do
k-means++ e termos constantes no argmin; (4) kernel lookup faz
`n/dim` iterações Python — com dim 2 são 1024 em 512x2048.

## Escopo

- `train_scaled_additive(..., moments_power=1.0)`: transforma os
  momentos por `m**power` renormalizado (média 1) antes de
  normalizar/treinar/encodar/ajustar escalas. `power=1` é o caminho
  027; `power=0,5` é o recomendado medido.
- Encode rápido sem mudar representação/taxa: k-means++ por
  expansão quadrática + `searchsorted` (mesma distribuição D²,
  determinístico; sequência RNG difere da implementação anterior),
  atualização de centros por `bincount`, argmin sem termo constante,
  refinamento pulado com 1 estágio (identidade exata).
- `scaled_additive_slab_kernel`: decodifica blocos de linhas
  (teto de 65.536 pesos/bloco) e multiplica via BLAS; nunca o denso
  inteiro. `scaled_additive_kernel`: híbrido medido — slab só
  com batch > 1 e `m < n`, lookup nos demais casos (o benchmark
  027 cronometrava sob tracemalloc, inflando o lookup; o 028
  cronometra sem tracing e mede pico à parte).
- Benchmark de modelo inteiro (Pythia-70m, fixture canônico
  conferido, fora do Git): PPL/MSE/bpw/encode das variantes dim
  8/4/2 e momentos crus/raiz contra INT4/FP16; kernel batch 1/64
  com pico tracemalloc. Calibração e avaliação em textos distintos.
- Sem mudança de formato/container, sem custo, nada deletado.
  Não aprova o D-15 G0 (70M/512 tokens não prova modelo pesado).

## Requisitos

- FR-001: `moments_power` validado (finito, > 0); sem momentos é
  ignorado apenas se for o default, senão erro explícito.
- FR-002: encode rápido determinístico; refinamento de 1 estágio
  pulado produz códigos idênticos ao caminho com refinamento.
- FR-003: kernels slab/híbrido conferem com o decode de referência
  (batch 1 e >1, m<n, m=n, m>n), `dense_weight_bytes_materialized=0`,
  slab limitado registrado em `max_decoded_slab_bytes`.
- FR-004: benchmark registra PPL/NLL, MSE de peso, bpw real,
  artefato, encode s, latência e pico por variante; smoke sintético.

## Critério de aceitação

- AC-001: PPL de modelo inteiro remedida na mesma taxa contra
  INT4/FP16 com números registrados mesmo se continuar atrás;
  encode e batch-1 remedidos contra INT4/FP16. G0 só muda com
  evidência de modelo pesado local com custo muito baixo.
