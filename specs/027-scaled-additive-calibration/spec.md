# Feature 027 — aditivo com escalas por grupo + calibração (causa da perplexidade)

Origem: medição de modelo inteiro (Pythia-70m, fixture canônico
166.029.852 bytes, SHA-256 conferido, fora do Git) em 2026-12-12:
aditivo 4 estágios nas 24 lineares deu PPL 379,8 contra INT4 8,79 e
FP16 5,05 na mesma taxa nominal, apesar de MSE de peso competitivo
num tensor (Feature 024). D-15 G0 segue NÃO aprovado; esta feature
ataca a causa, sem aprovar G0.

## Diagnóstico

O aditivo treinava um codebook global por matriz, sem magnitude por
grupo: linhas/grupos com RMS diferente da média da matriz são
representados na escala errada. Os baselines INT carregam uma escala
fp16 por (linha, grupo de 128 colunas). A Feature 006 deu escalas ao
VQ de 1 estágio; o aditivo (003/005) nunca as recebeu. Calibração de
ativações (009) existia para o aditivo, mas sozinha moveu pouco
(PPL 379,8 → 268,9): a causa principal é escala, não calibração.

## Escopo

- `ScaledAdditiveRepresentation`: códigos + codebooks + escalas fp16
  `(m, n/group)`, grupo padrão 128 (mesmo overhead do INT:
  16/128 = 0,125 bit/peso).
- `train_scaled_additive`: normalização RMS por grupo
  (moment-weighted com `moments`), clipping opcional dos outliers
  normalizados, treino/encode aditivo (ponderado com `moments`),
  escalas ajustadas por mínimos quadrados contra o peso original.
- `fit_additive_group_scales`: ajuste LS (ponderado opcional) sobre
  uma representação aditiva existente, em blocos de linhas.
- `scaled_additive_lookup_kernel`: lookup agrupado por escala, sem
  materializar o denso, uma tabela K×batch por vez.
- Benchmark de modelo inteiro: PPL do Pythia-70m vs FP16/INT2/INT4
  na mesma taxa (bpw com códigos+codebooks+escalas), memória e
  velocidade de kernel, tempo de encode. Calibração com texto
  distinto do texto de avaliação (512 tokens cada).
- Sem mudança de formato/container, sem custo, nada deletado, modelo
  e tokenizer fora do Git. Não aprova o D-15 G0.

## Requisitos

- FR-001: representação valida shapes/dtypes/grupo como as demais;
  `artifact_bytes` conta códigos+codebooks+escalas.
- FR-002: escalas LS nunca aumentam a distorção por grupo (antes do
  arredondamento fp16); denominador zero → escala 1,0.
- FR-003: kernel confere com o decode de referência (batch 1 e >1),
  `dense_weight_bytes_materialized = 0`, estatísticas registradas.
- FR-004: `moments` e `clip` validados deterministicamente; matriz
  zero não quebra treino/kernel.
- FR-005: benchmark registra PPL/NLL, bpw real, bytes de artefato,
  encode s, latência de kernel e pico tracemalloc por variante;
  smoke sintético sem modelo para testes.

## Critério de aceitação

- AC-001: PPL de modelo inteiro do aditivo escalado (+calibração)
  remedida contra FP16/INT2/INT4 na mesma taxa, com números
  registrados mesmo se continuar atrás do INT (resultado negativo é
  reportável). G0 só muda com evidência de rodar modelos pesados
  localmente com custo muito baixo — PPL de um modelo de 70M, sozinha,
  não aprova G0.
