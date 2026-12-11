# Feature 008 — Converge

Implementado: `refine_additive_joint` (descida por blocos sobre
centros+códigos, com guarda de MSE após arredondamento fp16) e
`train_additive_joint` (guloso + encode + refinamento). Representação,
taxa e kernels inalterados; nenhum arquivo de `benchmarks/results/`
tocado e nenhum número de benchmark alegado.

Medição sintética em escala de teste (não é benchmark; constituição
princípio 3): matriz gaussiana `generate_matrix(512, 512, seed=7)`,
treino guloso `sample_size=16384, iterations=10`, refinamento
`passes=3`, nesta VM:

| Estágios | MSE guloso | MSE conjunto | Ganho | Tempo do refinamento |
|---|---|---|---|---|
| 2 | 1,9701e-4 | 1,9104e-4 | -3,03% | 2,3 s |
| 4 | 2,1815e-5 | 2,0692e-5 | -5,15% | 4,9 s |

Mesmos bytes de codes/codebooks nos dois casos. Leitura honesta:
ganho real mas modesto em pesos i.i.d. sintéticos, ao custo de
~1 encode extra por passe no lado do encoder; não diz nada sobre
tensor real. Se vale pagar em escala 4096 (encode já custa dezenas
de segundos) é decisão de medição futura, registrada como T005
bloqueada por custo/G0.

Testes: `tests/test_joint_additive.py` (7 testes: monotonicidade
2/4 estágios, melhora estrita, passes crescentes, determinismo,
kernel vs referência, end-to-end, validação) + features 003/005
verdes na mesma rodada (18 testes).

Segue aberto: rate-distortion real (G0), calibração por ativações,
lookup por linhas e demais itens do inventário atrás da decisão de
linhagem; integridade/descritor atrás de D1-D5 (Feature 007).
