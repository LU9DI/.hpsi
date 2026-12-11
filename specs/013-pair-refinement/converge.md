# Feature 013 — Converge

Implementado: `refine_additive_pairs` (2-opt sobre códigos com
centros fixos: por par de estágios e subvetor, par exato dentro do
produto das shortlists dos centros individualmente mais próximos do
alvo, código vigente sempre candidato, guarda medida por passe,
momentos da 009 suportados). Representação, taxa, centros, kernels e
formato inalterados; nenhum resultado antigo de
`benchmarks/results/` tocado.

Benchmark sintético registrado em `benchmarks/results/feature013.md`
(script `benchmarks/feature013.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes, par
1 passe shortlist 16, batch held-out 64, tempos de encode cumulativos
(treino incluído) de uma única execução nesta VM compartilhada
(ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs base | Encode |
|---|---|---|---|---|
| 2 | beam (011) | 1,7938e-4 | — | 4,57 s |
| 2 | beam + par (013) | 1,7913e-4 | −0,14% | 5,21 s |
| 2 | beam-joint (012) | 1,7048e-4 | — | 10,95 s |
| 2 | beam-joint + par (013) | 1,7017e-4 | −0,18% | 11,61 s |
| 4 | beam (011) | 1,5546e-5 | — | 10,12 s |
| 4 | beam + par (013) | 1,5435e-5 | −0,71% | 13,83 s |
| 4 | beam-joint (012) | 1,4095e-5 | — | 26,32 s |
| 4 | beam-joint + par (013) | 1,4027e-5 | −0,48% | 30,08 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(2,259 bits/peso em 2 estágios; 4,509 em 4). Held-out rel. L2
acompanha o MSE (4 estágios: 0,08880 beam → 0,08860 beam+par;
0,08476 beam-joint → 0,08455 beam-joint+par). Latência do kernel
lookup é a mesma representação/kernel em todas as variantes; as
medianas registradas (14,0–28,3 ms) variam por ruído da VM, não pela
feature — nenhum ganho de kernel é alegado.

Ponderado (009, mesmo `w`, momentos sintéticos heterogêneos
`exp(N(0,1))` seed 1, treino/beam/par ponderados, held-out de 256
linhas com escalas de coluna `sqrt(momentos)`): distorção ponderada
1,9132e-4 → 1,8982e-4 (−0,78%, 2 estágios) e 1,9659e-5 → 1,9276e-5
(−1,94%, 4 estágios); rel. L2 held-out 0,25653 → 0,25553 e
0,08221 → 0,08137.

Shortlist e passes (protótipo, 256x256, 4 estágios, sobre o beam):
shortlist 4/16/32/256 (exato) dão MSE 2,3978e-5 / 2,3913e-5 /
2,3838e-5 / 2,3734e-5 — retorno decrescente e o exato custa ~25x o
shortlist 16 nesta referência (24,0 s contra 0,9 s); passes
adicionais saturaram já no primeiro passe neste caso (guarda encerra
sem piorar).

Alternativas medidas em protótipo nesta rodada e não escolhidas:
beam no treino guloso por resíduo (resíduo dos estágios seguintes
calculado por beam sobre o prefixo treinado) foi **pior** que o
padrão em 512x512/4 estágios após beam (1,5812e-5 contra 1,5546e-5)
e após beam-joint (1,4216e-5 contra 1,4095e-5), e idêntico em
2 estágios por construção; multi-restart de treino (4 seeds por
estágio, seleção pelo resíduo) ganhou ~0,5–1,0% sobre o beam a 4x o
custo de treino, sem garantia por subvetor — adiado, não rejeitado.

Leitura honesta: o ganho do par é pequeno (−0,14% a −0,71% plain,
−0,78%/−1,94% ponderado) porque beam + refinamento por coordenadas +
reajuste de centros já deixam poucos pares trocáveis; em troca é o
passo mais barato da escada (+0,6 s em 2 estágios, +3,7 s em 4,
contra +6,4/+16,2 s do beam-joint sobre o beam) e monotônico por
construção. É ganho de encoder na mesma taxa, em pesos sintéticos
i.i.d. — que não são tensor real: pesos reais têm estrutura
(correlação, outliers, escala por canal) que pode ampliar ou apagar
esse ganho, e nada aqui mede tensor real, ativações reais ou escala
4096 (T007, G0). Capacidade comprovada: 2-opt com shortlist melhor
que beam e beam-joint sozinhos, na mesma taxa, em sintético. Não
comprovado: valor em modelo real e custo aceitável em escala.

Testes: `tests/test_pair_refinement.py` (9 testes: monotonicidade vs
greedy/beam 2/4 estágios, melhora estrita sobre beam, passes e
shortlist crescentes, ponderado, 1 estágio, determinismo, kernel vs
referência, validação, smoke do benchmark). Suíte completa: 177
testes, OK (168 anteriores + 9).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, multi-restart de treino,
3-opt/shortlist adaptativa.
