# Feature 028 — Converge (2026-12-12)

Protocolo: Pythia-70m fixture canônico (166.029.852 B, SHA-256
conferido, fora do Git), forward NumPy próprio, 512 tokens de
avaliação, calibração em texto distinto (512 tokens), treino
k-means++ sample 32768/10 it. bpw conta códigos+codebooks+escalas
(INT: packed+escalas). Tempos nesta VM sob contenção variam
(encode dim2-sqrt medido 25,8 s e 39,4 s em duas rodadas; INT4
4,1–6,4 s); PPL/MSE/bpw são determinísticos e idênticos nas duas.

## Modelo inteiro (`benchmarks/results/feature028.*`)

| Variante | Escopo | PPL | bpw | Artefato MB | Encode s | MSE peso |
|---|---|---:|---:|---:|---:|---:|
| FP16 | — | 5,05 | — | — | — | — |
| INT4 | lineares | 8,79 | 4,125 | 9,73 | 6,4 | 3,95e-05 |
| dim 8, 4 est., momentos (027 refeito) | lineares | 12,45 | 4,292 | 10,13 | 228–234 | ~9e-04 |
| dim 4, 2 est., momentos^0,5 | lineares | 6,74 | 4,167 | 9,83 | 137,6 | 8,03e-05 |
| dim 2, 1 est., momentos | lineares | 6,99 | 4,135 | 9,76 | 39,3 | 1,74e-04 |
| **dim 2, 1 est., momentos^0,5** | lineares | **6,60** | 4,135 | 9,76 | 39,4 | 5,00e-05 |
| dim 2, momentos^0,5 | +embeddings | 8,96 | 4,128 | 36,32 | 81,8 | 2,91e-05 |
| INT4 (027) | +embeddings | 70,73 | 4,125 | 36,29 | 16,3 | — |
| dim 8 escalado+calib (027) | +embeddings | 22,44 | 4,173 | 36,72 | 521,8 | — |

O gap a 4 bits FECHOU e inverteu nas lineares: 6,60 contra 8,79 do
INT4 (−25% PPL) com bpw 4,135 contra 4,125 (+0,25%). Causa: dim 2/1
estágio aproxima melhor na mesma taxa e gasta menos codebook;
momentos^0,5 soma 6,99 → 6,60. MSE de peso continua pior que INT4
(5,00e-05 contra 3,95e-05): a distribuição do erro calibrado, não
o MSE, decide a PPL. Ressalva: o dim 8 refeito deu 12,45 contra
11,24 do 027 — a sequência RNG do k-means++ rápido mudou e há
variância de seed relevante; a comparação dim2 vs INT4 tem margem
grande, mas seed único em 512 tokens não é prova geral.

## Encode e kernel

Encode lineares: 271 s (027) → 25,8–39,4 s (dim2-sqrt), ainda
~6× o INT4. Kernel híbrido (mediana ms, pico MB; cronometrado sem
tracemalloc — o 027 cronometrava sob tracing e inflava o lookup):

| Forma | batch | híbrido | INT4 | denso fp32 |
|---|---:|---:|---:|---:|
| 512x2048 | 1 | 11,18 / 0,05 | 3,91 / 8,92 | 1,11 |
| 512x2048 | 64 | 121,7 / 0,76 | 102,6 / 9,04 | 99,3 |
| 2048x512 | 1 | 2,91 / 0,08 | 3,56 / 2,24 | 1,01 |
| 2048x512 | 64 | 28,1 / 1,71 | 98,4 / 2,75 | 95,6 |
| 1536x512 | 1 | 2,62 / 0,06 | 2,72 / 2,24 | 0,76 |
| 512x512 | 1 | 1,95 / 0,02 | 0,99 / 2,23 | 0,26 |
| 512x512 | 64 | 15,3 / 0,50 | 18,5 / 2,36 | 17,2 |

Batch 1 vence o INT4 em 2048x512/1536x512 e perde em
512x2048 (2,9×) e 512x512 (2,0×), com pico 28–180× menor.
Contra o denso fp32 segue 3–10× mais lento em batch 1: kernel
nativo continua necessário para decode.

## Veredito

AC-001 cumprido: gap de PPL a 4 bits fechado/invertido neste
protocolo, encode ~7–10× mais rápido que o 027, batch-1 misto.
D-15 G0 NÃO aprovado: um modelo de 70M em 512 tokens, seed único,
não prova rodar modelos pesados localmente com custo muito baixo;
encode ainda ~6× INT4 e batch-1 atrás do denso. Próximos ataques:
modelo maior, mais seeds/textos, joint refinement sobre dim 2,
kernel nativo.

Suíte completa: 290 testes, 1 falha pré-existente
(`test_adaptive_pair` benchmark smoke, colisão de numeração 018;
reproduzida idêntica na base 027 sem as mudanças desta feature).
