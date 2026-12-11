# Feature 016 — Converge

Implementado: `refine_additive_triple_joint` (1 passe por padrão:
triplo → reajuste de centros para os códigos refinados → triplo,
candidato só-reajuste também avaliado, guarda por passe contra a
entrada, momentos 009, `stages < 3` devolve a entrada).
Representação, taxa e kernels inalterados; nenhum resultado antigo
de `benchmarks/results/` tocado.

Benchmark sintético registrado em `benchmarks/results/feature016.md`
(script `benchmarks/feature016.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, beam-joint 2 passes,
par 1 passe shortlist 16, triplo shortlist 8 (largo 12), batch
held-out 64, tempos de encode cumulativos (treino incluído; ramo
beam-joint com um passe de par contado duas vezes — limite superior
divulgado no script) de uma única execução nesta VM compartilhada
(ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs bj+par+triplo8 | Encode |
|---|---|---|---|---|
| 3 | beam+par | 5,1907e-5 | — | 22,10 s |
| 3 | beam-joint+par+triplo8 | 4,7976e-5 | — | 63,03 s |
| 3 | beam-joint+par+triplo12 | 4,7912e-5 | −0,13% | 70,21 s |
| 3 | + triple-joint 1 passe | 4,7296e-5 | −1,42% | 73,34 s |
| 3 | + triple-joint 2 passes | 4,7272e-5 | −1,47% | 82,64 s |
| 4 | beam+par | 1,5435e-5 | — | 44,19 s |
| 4 | beam-joint+par+triplo8 | 1,3981e-5 | — | 162,80 s |
| 4 | beam-joint+par+triplo12 | 1,3952e-5 | −0,21% | 203,75 s |
| 4 | + triple-joint 1 passe | 1,3724e-5 | −1,84% | 209,29 s |
| 4 | + triple-joint 2 passes | 1,3710e-5 | −1,94% | 252,47 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(3,384 bits/peso em 3 estágios; 4,509 em 4). Held-out rel. L2
melhora junto (3 estágios 0,15635 → 0,15505; 4 estágios
0,08448 → 0,08374, batch 64). Latência do kernel lookup é a mesma
representação/kernel; medianas registradas (56–123 ms) variam por
ruído da VM — nenhum ganho de kernel é alegado.

Protótipos que decidiram a feature (512x512, 4 estágios, sobre
beam-joint+par+triplo8): só o reajuste de centros −1,79% relativo
em ~0,1 s (captura quase todo o passe); passe extra de
beam-joint+par+triplo −2,30% relativo a ~2x o tempo da rodada
triple-joint (composição do chamador, não duplicada); shortlist
adaptativa 25%@12+75%@4 sobre beam+par −0,62% ≈ triplo12 fixo
−0,64% sem economia de tempo; 4-opt shortlist 4/5 sobre beam+par
−0,04%/−0,09%, abaixo do triplo8 (−0,38%). Adaptativa e 4-opt
seguem adiados com essa evidência.

Ponderado (009, protótipo 256x256, momentos sintéticos heterogêneos
`exp(N(0,1))` seed 1, treino/beam/beam-joint/par/triplo ponderados
`sample_size=8192, iterations=8`, 4 estágios): distorção ponderada
2,460221e-5 → 2,346941e-5 (−4,60%, 1 passe). Escala/configuração
menores que o benchmark plain; leitura é só de sinal.

Leitura honesta: é o maior passo único sobre a melhor composição
existente desde o beam-joint — −1,42%/−1,84% (3/4 estágios) onde
alargar o shortlist do triplo ganha −0,13%/−0,21% — porque os
centros estavam desajustados dos códigos refinados, não porque a
busca de códigos melhorou. Em pesos i.i.d. sintéticos; pesos reais
têm estrutura que pode ampliar ou apagar o ganho, e nada aqui mede
tensor real, ativações reais ou escala 4096 (T007, G0). O que fica
comprovado: alternar triplo↔reajuste nunca entrega pior que a
entrada na mesma taxa em sintético e fecha a lacuna 012×015. Não
comprovado: que se pague em modelo real ou em escala.

Testes: `tests/test_triple_joint.py` (9 testes: guarda vs melhor
pipeline e vs entrada 3/4 estágios, melhora estrita, passes extras
nunca piores, ponderado, `stages<3` inalterado, determinismo,
kernel vs referência, validação, smoke do benchmark). Suíte
completa OK (exit 0); contagem estática de métodos de teste:
204 (195 anteriores + 9 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, shortlist adaptativa e 4-opt
(prototipados, sem evidência a favor), beam-joint por restart,
reajuste puro para 1–2 estágios.
