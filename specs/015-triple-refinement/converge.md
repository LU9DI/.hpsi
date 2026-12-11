# Feature 015 — Converge

Implementado: `refine_additive_triples` (1 passe, shortlist 8 por
padrão, incumbente sempre candidato, guarda por passe contra a
entrada, momentos 009, `stages < 3` devolve a entrada). Representação,
taxa e kernels inalterados; nenhum resultado antigo de
`benchmarks/results/` tocado.

Benchmark sintético registrado em `benchmarks/results/feature015.md`
(script `benchmarks/feature015.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, par 1 passe shortlist 16,
triplo 1 passe shortlist 8, batch held-out 64, tempos de encode
cumulativos (treino incluído) de uma única execução nesta VM
compartilhada (ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs beam+par | Encode |
|---|---|---|---|---|
| 3 | beam+par | 5,1907e-5 | — | 36,67 s |
| 3 | beam+par+par | 5,1907e-5 | ≈0,00% | 43,77 s |
| 3 | beam+par+triplo8 | 5,1848e-5 | −0,11% | 43,46 s |
| 4 | beam+par | 1,5435e-5 | — | 55,21 s |
| 4 | beam+par+par | 1,5433e-5 | −0,01% | 63,38 s |
| 4 | beam+par+triplo8 | 1,5377e-5 | −0,38% | 70,18 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(3,384 bits/peso em 3 estágios; 4,509 em 4). O segundo passe de par
confirma saturação do 2-opt (≈0 nos dois casos) custando parecido
com o triplo em 3 estágios; o triplo é o passo que ainda compra
MSE. Held-out rel. L2: 3 estágios piora levemente
(0,16268 → 0,16277) apesar do MSE menor — ruído de batch de 64,
reportado como está; 4 estágios melhora (0,08860 → 0,08842).
Latência do kernel lookup é a mesma representação/kernel; medianas
registradas (75,6–94,4 ms) variam por ruído da VM — nenhum ganho de
kernel é alegado.

Protótipo de shortlist (512x512, sobre beam+par): 4 estágios
shortlist 4/8/12 = −0,09%/−0,38%/−0,64% MSE; 3 estágios
−0,02%/−0,12%/−0,27%. Shortlist 12 ganha mais a ~2,2x o tempo do 8
(13,1 s vs 5,9 s só do passo triplo, 4 estágios) — fica como opção
explícita, default 8 pelo custo cúbico.

Ponderado (009, protótipo 256x256, momentos sintéticos heterogêneos
`exp(N(0,1))` seed 1, treino/beam/par ponderados
`sample_size=8192, iterations=8`): distorção ponderada
3,0604e-5 → 3,0526e-5 (−0,25%, 4 estágios). Escala/configuração
menores que o benchmark plain; leitura é só de sinal.

Leitura honesta: o ganho é pequeno (−0,11%/−0,38%) mas é o maior
passo de refinamento restante sobre beam+par nesta escada — maior
que par extra (≈0) e, em 4 estágios, comparável ao multi-restart
014 (−0,47% em 2 estágios, 0% em 4) por fração do custo extra dele.
Em pesos i.i.d. sintéticos; pesos reais têm estrutura que pode
ampliar ou apagar o ganho, e nada aqui mede tensor real, ativações
reais ou escala 4096 (T007, G0). O que fica comprovado: 3-opt com
shortlist nunca entrega pior que a entrada na mesma taxa em
sintético e escapa do ótimo local de pares. Não comprovado: que se
pague em modelo real ou em escala.

Testes: `tests/test_triple_refinement.py` (9 testes: guarda vs
beam+par 3/4 estágios, melhora estrita, passes/shortlist nunca
pioram, ponderado, `stages<3` inalterado, determinismo, kernel vs
referência, validação, smoke do benchmark). Suíte completa OK (exit 0); contagem estática de métodos de teste:
195 (186 anteriores + 9 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, shortlist adaptativa, 4-opt,
beam-joint por restart.
