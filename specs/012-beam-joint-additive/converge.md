# Feature 012 — Converge

Implementado: `refine_additive_beam_joint` (alternância beam →
reajuste sequencial de centroides para os códigos do beam → beam,
com guardas contra a entrada e contra o beam puro e parada quando um
passe não melhora) e `train_additive_beam_joint` (treino guloso,
ponderado se `moments`, + beam + alternância). Representação, taxa,
kernels e formato inalterados; nenhum resultado antigo de
`benchmarks/results/` tocado.

Benchmark sintético registrado em `benchmarks/results/feature012.md`
(script `benchmarks/feature012.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, joint 3 passes,
beam-joint 2 passes, batch held-out 64, tempos de encode cumulativos
(treino incluído) de uma única execução nesta VM compartilhada
(ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs guloso | vs beam | Encode |
|---|---|---|---|---|---|
| 2 | guloso (003) | 1,9701e-4 | — | — | 3,25 s |
| 2 | joint (008) | 1,9104e-4 | −3,03% | — | 5,17 s |
| 2 | beam (011) | 1,7938e-4 | −8,95% | — | 7,35 s |
| 2 | joint → beam (008→011) | 1,7559e-4 | −10,87% | −2,11% | 11,86 s |
| 2 | beam-joint (012) | 1,7048e-4 | −13,47% | −4,96% | 21,85 s |
| 4 | guloso (003) | 2,1815e-5 | — | — | 8,06 s |
| 4 | beam (011) | 1,5546e-5 | −28,74% | — | 21,65 s |
| 4 | beam-joint (012) | 1,4095e-5 | −35,39% | −9,33% | 44,08 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(2,259 bits/peso em 2 estágios; 4,509 em 4). Held-out rel. L2
acompanha o MSE (2 estágios: 0,31906 guloso → 0,30162 beam →
0,29417 beam-joint; 4 estágios: 0,10521 → 0,08880 → 0,08476).
Latência do kernel lookup é a mesma representação/kernel em todas as
variantes; as medianas registradas (14,7–35,0 ms) variam por ruído da
VM, não pela feature — nenhum ganho de kernel é alegado.

Ponderado (009, mesmo `w`, 2 estágios, ativações sintéticas sigma=1,
momentos de calibração disjunta de 256 linhas, held-out disjunto de
256 linhas): distorção ponderada 5,3476e-5 (guloso ponderado) →
4,2063e-5 (beam) → 3,9812e-5 (beam-joint, −5,35% vs beam); rel. L2
held-out 0,16595 → 0,14810 → 0,14377; MSE de pesos 7,9426e-4 →
6,1257e-4 → 6,0003e-4.

Observação que motivou a feature, medida no protótipo com a mesma
configuração: `refine_additive_joint` (008) partindo da representação
do beam devolve a entrada sem ganho (MSE idêntico ao do beam, 2 e 4
estágios) — a recodificação gulosa perde o ganho do beam e a guarda
rejeita o candidato. A alternância da 012 é o que destrava o reajuste
de centros para atribuições do beam.

Leitura honesta: o ganho sobre o beam puro é real mas menor que o do
beam sobre o guloso (−4,96%/−9,33% contra −8,95%/−28,74%) e custa
~3,0x/2,0x o tempo de encode do pipeline beam nesta referência
Python (até 3 beams completos, cada um com o guloso da guarda da
011). É ganho de encoder na mesma taxa, em pesos sintéticos i.i.d. —
que não são tensor real: pesos reais têm estrutura (correlação,
outliers, escala por canal) que pode ampliar ou apagar esse ganho, e
nada aqui mede tensor real, ativações reais ou escala 4096 (T006,
G0). Capacidade comprovada: alternância beam↔centroides melhor que
beam puro e que joint→beam, na mesma taxa, em sintético. Não
comprovado: valor em modelo real e custo aceitável em escala.

Testes: `tests/test_beam_joint_additive.py` (10 testes:
monotonicidade vs entrada/beam 2/4 estágios, melhora estrita sobre o
beam, passes crescentes, ponderado, determinismo, kernel vs
referência, end-to-end plain/ponderado, validação, smoke do
benchmark). Suíte completa: 168 testes, OK (158 anteriores + 10).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, beam no treino guloso por
resíduo.
