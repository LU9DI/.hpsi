# Feature 023 — Converge

Implementado conforme spec: `code_usage_stats(rep)` em
`hpsi/codec.py` mede, somente leitura, entropia empírica por
estágio, desperdício vs taxa fixa log2 K, centros mortos e
perplexidade para as representações aditiva, codebook e escalada,
com agregados em bits/peso. Nenhuma mudança de formato, taxa,
treino ou kernel; D-15 G0 intacto, sem fixture sintético como gate.
(Numerada 023 porque a Feature 022 beam-joint mergeou antes, PR
#21; base rebaseada sobre a main ce1504c.)

Benchmark sintético registrado em
`benchmarks/results/feature023.md` (script
`benchmarks/feature023.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino greedy com init
k-means++ `sample_size=16384, iterations=10`, encode beam 8, sem
pair refinement/multi-restart (o diagnóstico é sobre os códigos,
não sobre o pipeline), batch held-out 64:

| Estágios | Entropia bits/código por estágio | Centros mortos | Taxa fixa bits/peso | Piso entrópico bits/peso | Desperdício bits/peso | MSE |
|---|---|---|---|---|---|---|
| 2 | 7,951 / 7,982 | 0 / 0 | 2,000 | 1,992 | 0,008 | 1,7898e-4 |
| 4 | 7,948 / 7,980 / 7,908 / 7,797 | 0 em todos | 4,000 | 3,954 | 0,046 | 1,5528e-5 |

Leitura honesta: nesta seed sintética o uso dos códigos é quase
uniforme (perplexidade 222–253 de K=256, nenhum centro morto) e o
desperdício total é 0,4% (2 estágios) a 1,2% (4 estágios) da taxa
dos códigos — codificação entrópica independente por estágio
compraria no máximo isso, antes de overhead de índice e perda de
acesso aleatório; não paga uma mudança de formato com esta
evidência. O desperdício cresce nos estágios tardios (estágio 3:
0,203 bits/código), o que é onde uma futura spec de formato
teria de olhar primeiro. O piso ignora correlação entre estágios
(entropia conjunta ≤ soma das marginais), então o ganho real de
codificação conjunta poderia ser maior — não medido aqui. Pesos
reais estruturados podem ter distribuição bem menos uniforme;
nada aqui mede tensor real ou escala 4096 (T006, G0).
Comprovado: diagnóstico determinístico e somente leitura com
entropias exatas em distribuições conhecidas. Não comprovado:
desperdício em tensor real, entropia conjunta entre estágios.

Testes: `tests/test_code_usage_entropy.py` (8 testes: uniforme =
log2 K sem desperdício, código único = 0 com centros mortos,
50/25/25 = 1,5 bits, agregados aditivos, representação escalada,
não-mutação/determinismo, tipo inválido, smoke do benchmark).
Suíte completa OK na base anterior (258 testes) e testes da
feature OK após o rebase sobre ce1504c; CI do PR roda a suíte
completa sobre a main atual.

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, inicialização ciente
de saída com covariância completa, entropia conjunta entre
estágios e desperdício em tensor real (só com G0).
