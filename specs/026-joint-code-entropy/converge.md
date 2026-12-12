# Feature 026 — Converge

Implementado conforme spec: `joint_code_usage_stats` (somente
leitura, só `AdditiveRepresentation`) mede por par adjacente
entropia conjunta/condicional e MI plug-in + corrigida por
Miller–Madow (sem clamp), e agrega piso independente (023) vs
piso em cadeia adjacente em bits/peso. Sem mudança de
formato/taxa/kernel; D-15 G0 segue NÃO aprovado. O passo natural
da 025 (triple-joint no tensor real da 024) e escala 4096 seguem
abertos por custo do pipeline completo; esta rodada executou o
item menor do converge da 023 (entropia conjunta entre estágios).

Benchmark sintético em `benchmarks/results/feature026.md`
(script `benchmarks/feature026.py`, pasta separada): gaussiana
i.i.d. 1024x1024 seed 7, greedy k-means++ + beam 8, amostra
16384x10, 131.072 códigos/estágio, mesma taxa:

| Variante | Par | MI plug-in | MI Miller–Madow | MI embaralhado |
|---|---|---|---|---|
| 2 estágios | 0->1 | 0,5120 | 0,2248 | 0,4069 |
| 4 estágios | 0->1 | 0,4941 | 0,2053 | 0,4052 |
| 4 estágios | 1->2 | 0,4373 | 0,1506 | 0,3998 |
| 4 estágios | 2->3 | 0,4471 | 0,1967 | 0,3667 |

Leitura honesta: o MI plug-in é dominado pelo viés do estimador
(baseline embaralhado, sem pareamento, já mede 0,37–0,41
bits/código com 131 mil amostras frente a 65.536 bins conjuntos).
A correção Miller–Madow de primeira ordem subcorrige neste regime
esparso (0,15–0,22 restantes). O excesso sobre o baseline
embaralhado — a estimativa mais crível aqui — é 0,04–0,11
bits/código por par: ganho conjunto adjacente de ~0,013
bits/peso em 2 estágios e ~0,026 em 4 (~0,6% da taxa dos
códigos), antes de qualquer overhead de modelo de contexto e
custo de acesso aleatório. Ou seja: neste sintético há correlação
adjacente real mas pequena; codificação entrópica conjunta não
paga formato com esta evidência, somando-se ao desperdício
marginal pequeno da 023. Nada aqui mede tensor real, onde a
correlação pode ser maior.

Testes: `tests/test_joint_code_entropy.py` (7 testes: estágios
idênticos MI=H, grade independente MI=0 com MM negativo sem
clamp, estágio único sem pares, soma de MI em 3 estágios,
não-mutação/determinismo, tipo inválido, smoke do benchmark),
7/7 OK. Suíte completa: 289 testes; a única falha inicial era
pré-existente na main (colisão das duas Features 018 sobre
`benchmarks/feature018.py`, que quebrava o smoke adaptativo) —
corrigida nesta rodada restaurando o benchmark adaptativo como
`benchmarks/feature018_adaptive_pair.py` (do commit e729bcf, com
relatórios próprios) e apontando o smoke para ele; suíte
completa verde na reexecução.

Segue aberto: triple-joint e demais pipelines no tensor real
(024), escala 4096, 4-opt, triple-joint/beam-joint em todos os
restarts, integridade/descritor atrás de D1–D5 (Feature 007),
lookup por linhas atrás da decisão de linhagem, entropia
conjunta não-adjacentemente e em tensor real.
