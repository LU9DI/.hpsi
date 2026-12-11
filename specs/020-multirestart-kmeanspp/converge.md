# Feature 020 — Converge

Implementado conforme spec: `init` em `train_additive_multirestart`
repassado a todos os restarts (baseline incluído), plain e
ponderado, validado antes de treinar. Default `init="forgy"`
reproduz a Feature 014 exatamente (teste de igualdade; e o
benchmark abaixo reproduz os MSE da 014: 1,7828e-4 / 1,5435e-5).
A guarda compara contra o pipeline de 1 restart com o mesmo init.
Representação, taxa e kernels inalterados; D-15 G0 intacto, sem
fixture sintético como gate.

Benchmark sintético registrado em
`benchmarks/results/feature020.md` (script
`benchmarks/feature020.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, par 1 passe
shortlist 16, batch held-out 64, tempos cumulativos de uma
execução nesta VM compartilhada (ruidosos — ex.: 2 estágios Forgy
mais lento que k-means++ não é efeito do init, é ruído):

| Estágios | Pipeline | MSE de pesos | vs mr4 Forgy | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | multi-restart 4, Forgy | 1,7828e-4 | — | 0,30182 | 42,5 |
| 2 | multi-restart 4, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 34,0 |
| 2 | multi-restart 2, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 17,5 |
| 4 | multi-restart 4, Forgy | 1,5435e-5 | — | 0,08860 | 57,6 |
| 4 | multi-restart 4, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 59,5 |
| 4 | multi-restart 2, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 47,9 |

Mesmos bytes dentro de cada contagem de estágios (2,259
bits/peso em 2; 4,509 em 4). Nos dois estágios, mr2 k-means++
entrega exatamente o mesmo resultado que mr4 k-means++ (o
vencedor estava entre os 2 primeiros restarts) por ~metade/~80%
do tempo medido; e contra o 1-restart k-means++ da 019
(1,7862e-4 / 1,5363e-5), os restarts ainda compram
−0,35%/−1,71% — os mecanismos não se anulam neste sintético.

Leitura honesta: compor os dois ganha nos dois estágios em MSE
de pesos (−0,16%/−2,17% sobre mr4 Forgy), com o ganho
concentrado em 4 estágios; o held-out rel. L2 piora em 2
estágios (0,30182 → 0,30311, batch 64, ruído plausível —
reportado como está) e melhora em 4 (0,08860 → 0,08830). Que
mr2 empate mr4 aqui é um fato desta seed, não uma regra: com
outra seed o restart vencedor pode ser o 3º/4º. Não é troca de
default de init nem de restarts; é opção de encoder guardada
contra o mesmo init. Pesos reais estruturados podem ampliar ou
apagar o efeito, e nada aqui mede tensor real ou escala 4096
(T006, G0). Comprovado: composição determinística, compatível
bit a bit no default, guarda preservada, mesma taxa. Não
comprovado: transferência para modelo real, estabilidade do
empate mr2=mr4 entre seeds, sobrevivência sob
beam-joint/triple-joint.

Testes: `tests/test_multirestart_kmeanspp.py` (7 testes: default
idêntico ao Forgy, `restarts=1` k-means++ idêntico ao pipeline
manual, guarda vs mesmo init, determinismo/diferença, ponderado
com guarda, validação, smoke do benchmark). Suíte completa: 236 testes, OK
(229 anteriores + 7 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint por
restart, medir k-means++ sob beam-joint/triple-joint, init misto
por restart.
