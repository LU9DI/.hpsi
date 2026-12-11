# Feature 018 — Converge

Implementado: `refine_additive_pair_joint` (1 passe por padrão:
par → reajuste de centros para os códigos refinados → par,
candidato só-reajuste também avaliado, guarda por passe, momentos
009; com 1 estágio o passo de códigos é re-codificação exata).
Representação, taxa e kernels inalterados; nenhum resultado antigo
de `benchmarks/results/` tocado. Nasceu como Feature 017 e foi
renumerada para 018 no rebase sobre a shortlist adaptativa
(Feature 017, PR 15) e depois sobre o k-means++ (Feature 019,
PR 17), sem duplicar nenhuma das duas.

Benchmark sintético registrado em `benchmarks/results/feature018.md`
(script `benchmarks/feature018.py`, pasta separada) rodou no
tamanho padrão do script, 4096x4096 — escala que as features
anteriores não tinham registrado — matriz gaussiana i.i.d.
`generate_matrix(4096, 4096, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes,
par shortlist 16, batch held-out 64, tempos de encode cumulativos
(treino incluído; ramo beam-joint com um passe de par contado duas
vezes — limite superior divulgado no script) de uma única execução
nesta VM compartilhada sob contenção de outras frentes (muito
ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs beam-joint+par | Encode |
|---|---|---|---|---|
| 1 | beam | 8,0942e-5 | — | 87,09 s |
| 1 | beam-joint | 7,9872e-5 | — | 337,03 s |
| 1 | + joint 008 (3 passes) | 7,9375e-5 | −0,62% | 376,12 s |
| 1 | + pair-joint 1 passe | 7,9658e-5 | −0,27% | 381,00 s |
| 1 | + pair-joint 2 passes | 7,9501e-5 | −0,46% | 420,63 s |
| 2 | beam+par | 2,3807e-5 | — | 900,38 s |
| 2 | beam-joint+par | 2,3170e-5 | — | 1873,29 s |
| 2 | + joint 008 (3 passes) | 2,3170e-5 | 0,00% (entrada) | 2018,01 s |
| 2 | + pair-joint 1 passe | 2,3099e-5 | −0,31% | 1996,74 s |
| 2 | + pair-joint 2 passes | 2,3090e-5 | −0,35% | 2120,66 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(1,002 bits/peso em 1 estágio; 2,004 em 2). Held-out rel. L2
melhora junto em 2 estágios (0,30844 → 0,30783, batch 64).
Latência do kernel lookup é a mesma representação/kernel; medianas
registradas (132–726 ms) variam por ruído da VM — nenhum ganho de
kernel é alegado.

Protótipos 512x512 (mesma configuração): 2 estágios sobre
beam-joint+par (1,7017e-4): só-reajuste −0,72% relativo,
par→reajuste→par 1,6865e-4 (−0,89%); joint 008 devolveu a entrada.
1 estágio sobre beam-joint: −0,29%. 256x256/2 estágios: −1,29%.
O ganho relativo encolhe com a escala (−1,29% → −0,89% → −0,31%
em 256/512/4096, 2 estágios) — leitura honesta: em 4096 os centros
já estão melhor ajustados aos códigos (mais subvetores por centro),
e o que resta é pequeno, embora a guarda garanta nunca pior na
mesma taxa. Em 1 estágio o joint 008 ganha mais que o pair-joint
em 4096 (−0,62% vs −0,27%): sem par para preservar, a
re-codificação gulosa do 008 não perde nada e seus 3 passes de
reajuste sequencial vencem 1 passe aqui; o valor da feature é
2 estágios, onde o 008 devolve a entrada e o triple-joint (016)
não roda.

Ponderado (009): coberto por teste de guarda em distorção
ponderada (1 e 2 estágios); sem benchmark ponderado registrado.

Leitura honesta: fecha a lacuna 1–2 estágios do converge da 016
com ganho real mas decrescente em escala, em pesos i.i.d.
sintéticos; pesos reais têm estrutura que pode ampliar ou apagar o
ganho, e nada aqui mede tensor real ou ativações reais (G0). O que
fica comprovado: alternar par↔reajuste nunca entrega pior que a
entrada na mesma taxa em sintético, inclusive em 4096. Não
comprovado: que se pague em modelo real.

Testes: `tests/test_pair_joint.py` (8 testes: guarda vs melhor
pipeline e vs entrada 1/2 estágios, melhora estrita, passes extras
nunca piores, ponderado, determinismo, kernel vs referência,
validação, smoke do benchmark). Suíte completa OK local sobre a
main com 017+019 (contagem no PR).

Segue aberto: rate-distortion em tensor real (G0),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt e beam-joint por
restart (prototipados/adiados), par adaptativo (frente paralela
observada, não duplicada aqui).
