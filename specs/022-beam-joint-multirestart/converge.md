# Feature 022 — Converge

Implementado conforme spec: `joint_passes` (default 0) em
`train_additive_multirestart`; com `>= 1`, o pipeline final de
baseline e finalista guloso vira beam -> beam-joint (012) -> par
(013), plain e ponderado. Seleção do finalista segue gulosa;
restarts não-finalistas não pagam joint. Default reproduz a 021
(o benchmark abaixo reproduz os MSE da 021 no joint0:
1,7799e-4 e 1,5100e-5). Representação, taxa e kernels inalterados;
D-15 G0 intacto, sem fixture sintético como gate.

Benchmark sintético registrado em
`benchmarks/results/feature022.md` (script
`benchmarks/feature022.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, mr4, beam 8, par 1 passe
shortlist 16, batch held-out 64, tempos cumulativos de uma
execução nesta VM compartilhada (ruidosos):

| Estágios | Pipeline | MSE de pesos | vs misto joint0 | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | mr4 misto, joint0 (021) | 1,7799e-4 | — | 0,30311 | 63,3 |
| 2 | mr4 misto, joint1 | 1,7219e-4 | −3,26% | 0,29649 | 82,0 |
| 2 | mr4 Forgy, joint1 | 1,7218e-4 | −3,27% | 0,29719 | 69,9 |
| 4 | mr4 misto, joint0 (021) | 1,5100e-5 | — | 0,08830 | 77,9 |
| 4 | mr4 misto, joint1 | 1,4279e-5 | −5,44% | 0,08584 | 139,8 |
| 4 | mr4 Forgy, joint1 | 1,4519e-5 | −3,85% | 0,08624 | 170,1 |

Mesmos bytes dentro de cada contagem de estágios (2,259
bits/peso em 2; 4,509 em 4). Beam-joint no pipeline final compra
−3,3%/−5,4% de MSE sobre o pipeline da 021 nesta seed, com
held-out melhorando junto (diferente do padrão 019–021), pagando
encode maior (ordem de +30%/+80% no misto; tempos ruidosos, só
ordem de grandeza). Sob joint, misto e Forgy empatam em 2
estágios (Forgy 0,01% à frente) e o misto fica −1,65% à frente
em 4 — ou seja, o init misto não é diluído pelo pipeline mais
forte nesta seed, mas também não se separa do Forgy em 2.

Leitura honesta: joint no final é o maior ganho de encoder das
rodadas recentes nesta seed sintética, a custo de encode; segue
opção (default 0), não padrão, até mais seeds/escala/tensor real
(G0). Não mede seleção pós-joint (joint em todos os restarts),
joint_passes > 1, triple-joint no final, nem tensor real.
Comprovado: guarda preservada, mesma taxa, ganho sintético com
held-out acompanhando. Não comprovado: transferência real,
estabilidade entre seeds, custo em 4096.

Testes: `tests/test_beam_joint_multirestart.py` (7 testes:
default idêntico ao pipeline 021, `restarts=1` joint idêntico ao
pipeline único manual, guarda vs 1 restart joint, determinismo,
ponderado com guarda, validação, smoke do benchmark). Suíte
completa OK: 257 testes (250 na main 9130f38 + 7 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint em todos
os restarts/seleção pós-joint, triple-joint no pipeline final do
multi-restart, inicialização ciente de saída com covariância
completa e diagnóstico de entropia de códigos (ideias pesquisadas
em `docs/ideas-inventory-2026-12-11.md`).
