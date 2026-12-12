# Feature 027 — Converge (2026-12-12)

Protocolo: Pythia-70m fixture canônico (166.029.852 B, SHA-256
conferido, fora do Git), forward NumPy próprio, 512 tokens de
avaliação, calibração em texto distinto (512 tokens), treino
k-means++ sample 32768/10 it, greedy+refinement. bpw conta
códigos+codebooks+escalas (INT: packed+escalas).

## Causa isolada (4 estágios, 24 lineares)

| Variante | PPL | bpw |
|---|---:|---:|
| FP16 | 5,05 | — |
| aditivo puro | 379,8 | 4,167 |
| só calibração (momentos) | 268,9 | 4,167 |
| só escalas grupo 128 | 11,43 | 4,292 |
| escalas + calibração | 11,24 | 4,292 |
| escalas grupo 64 + calib. | 10,88 | 4,417 |
| escalas + calib. + clip 3,0 | 16,60 | 4,292 |
| INT4 (grupo 128) | 8,79 | 4,125 |

A causa principal era a ausência de escalas por grupo (379,8 →
11,43); calibração sozinha é menor (→268,9) e soma pouco sobre as
escalas (11,43 → 11,24). Clip de outliers normalizados piorou;
grupo 64 ganha pouco por +0,125 bpw. Padrão adotado: grupo 128,
sem clip, calibração opcional.

## Modelo inteiro remedido (`benchmarks/results/feature027.*`)

| Variante | Escopo | PPL | bpw | Artefato MB | Encode s |
|---|---|---:|---:|---:|---:|
| INT2 | lineares | 2.698,3 | 2,125 | 5,01 | 3,8 |
| escalado+calib 2 | lineares | 276,6 | 2,208 | 5,21 | 128,7 |
| INT4 | lineares | 8,79 | 4,125 | 9,73 | 3,9 |
| escalado+calib 4 | lineares | 11,24 | 4,292 | 10,13 | 271,0 |
| INT4 | +embeddings | 70,73 | 4,125 | 36,29 | 16,3 |
| escalado+calib 4 | +embeddings | 22,44 | 4,173 | 36,72 | 521,8 |

Antes (aditivo puro): 2 estágios lineares 3.917; 4 estágios
lineares 379,8; 4 +embeddings 6.491. O escalado vence o INT a
2 bits (10×) e com embeddings a 4 bits (3,2×), mas perde nas
lineares a 4 bits (11,24 vs 8,79, com bpw maior pelo codebook).
Encode segue ~70× mais lento que INT.

## Kernel/memória (mediana, 7 trials)

512×2048 batch 64: escalado 155,7 ms, pico 0,56 MB; aditivo puro
151,8 ms/0,37 MB; INT4 74,9 ms/9,05 MB; denso fp32 71,9 ms.
2048×512 batch 64: escalado 54,7 ms/1,74 MB vence INT4 83,1 ms e
denso 70,1 ms. Batch 1 segue lento (25,9 ms vs INT4 3,7 ms em
512×2048): kernel Python/NumPy, nativo continua necessário p/ decode.
Memória de pico do caminho escalado é ~16× menor que o INT
(chunked dequant) em 512×2048.

## Veredito

AC-001 cumprido (remedido na mesma taxa, números registrados).
D-15 G0 NÃO aprovado: qualidade a 4 bits nas lineares ainda atrás
do INT4, encode muito lento, decode batch-1 lento, e um modelo de
70M em 512 tokens não prova rodar modelos pesados localmente com
custo muito baixo. Próximos ataques plausíveis: joint refinement
sobre o normalizado, beam, momentos com teto/potência, e kernel
nativo — medindo sempre PPL de modelo inteiro, não MSE de tensor.
