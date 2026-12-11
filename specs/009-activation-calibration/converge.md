# Feature 009 — Converge

Implementado: `diagonal_moments` (normalizado, só calibração),
`train_codebook_weighted` e `encode_codebook_weighted` (distorção
ponderada por `E[x_j^2]` por coordenada). Representação/taxa da
Feature 004 inalteradas; momentos não persistem no artefato.

Medição sintética em escala de teste (não é benchmark, não é claim
real): `w = generate_matrix(512, 512, seed=7)`, VQ dim 4 K=256,
`sample_size=65536, iterations=25`; ativações sintéticas com escala
por coluna `exp(sigma * N(0,1))`, calibração e held-out disjuntos
(256 linhas cada, rng seed 1), momentos só da calibração:

| sigma | rel. L2 held-out puro | rel. L2 ponderado | MSE pesos puro | MSE pesos ponderado |
|---|---|---|---|---|
| 0,5 | 0,30646 | 0,26315 | 1,846e-4 | 2,569e-4 |
| 1,0 | 0,30817 | 0,14843 | 1,846e-4 | 5,945e-4 |
| 1,5 | 0,30442 | 0,08489 | 1,846e-4 | 8,451e-4 |

Leitura honesta: quanto mais heterogênea a ativação, maior o ganho
de saída na mesma taxa — e pior o MSE de pesos, que é exatamente a
troca. Com ativações i.i.d. (sigma=0) o ganho esperado é ~0 por
construção. Nada aqui mede modelo real; ativações reais seguem
bloqueadas (T005/G0).

Testes: `tests/test_activation_calibration.py` (6 testes: ganho
held-out mesma taxa, normalização/invariância de escala, momentos
uniformes ≈ puro, determinismo, momento zero, validação).

Follow-up implementado na mesma rodada: aditivo ponderado
(`train_additive_codebooks_weighted` + `encode_additive_weighted`,
mesma estrutura gulosa+refinamento da Feature 003 com critério
ponderado). Sintético 512x512, sigma=1, 2 estágios dim 8,
sample 16384/iterações 10: rel. L2 held-out 0,31789 (puro) ->
0,16595 (ponderado), MSE de pesos 1,97e-4 -> 7,94e-4. Joint ponderado (008 x 009) implementado em seguida:
`refine_additive_joint(..., moments=...)`, guarda por distorção
ponderada, caminho puro bit-idêntico.
INT ponderado também implementado (`quantize_int_weighted`, busca de
escala por MSE ponderado): sintético 512x512 sigma=1, rel. L2
held-out INT4 0,10026 -> 0,08043, INT2 0,37692 -> 0,32251.
