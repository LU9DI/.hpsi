# Feature 014 — Converge

Implementado: `train_additive_multirestart` (4 restarts por padrão,
seeds `seed + r * 10007`, fase 1 treino guloso + encode guloso +
distorção medida por restart retendo só baseline e melhor guloso,
fase 2 beam 011 + par 013 nos dois candidatos, devolve o melhor
medido; empate fica o baseline). Representação, taxa e kernels
inalterados; nenhum resultado antigo de `benchmarks/results/`
tocado.

Benchmark sintético registrado em `benchmarks/results/feature014.md`
(script `benchmarks/feature014.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, par 1 passe shortlist
16, restarts 4, batch held-out 64, tempos de encode cumulativos
(treino incluído) de uma única execução nesta VM compartilhada
(ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Pipeline | MSE de pesos | vs baseline | Encode |
|---|---|---|---|---|
| 2 | beam+par 1 restart | 1,7913e-4 | — | 7,90 s |
| 2 | multi-restart 4 (014) | 1,7828e-4 | −0,47% | 17,47 s |
| 4 | beam+par 1 restart | 1,5435e-5 | — | 18,50 s |
| 4 | multi-restart 4 (014) | 1,5435e-5 | 0,00% | 62,48 s |

Mesmos bytes de artefato dentro de cada contagem de estágios
(2,259 bits/peso em 2 estágios; 4,509 em 4). Em 4 estágios o
resultado é o próprio baseline (a guarda devolveu o restart 0: o
finalista guloso não bateu o baseline no pipeline final), então
MSE e held-out rel. L2 são idênticos. Em 2 estágios o MSE cai
−0,47%, mas o held-out rel. L2 de 64 linhas piora levemente
(0,30134 → 0,30182) — dentro do ruído de um batch pequeno, e
reportado como está: ganho de MSE de pesos não virou ganho
held-out medido neste caso. Latência do kernel lookup é a mesma
representação/kernel; as medianas registradas (14,1–38,8 ms) variam
por ruído da VM — nenhum ganho de kernel é alegado.

Protótipo com os 4 restarts avaliados por completo (beam+par em
todos, 512x512): 2 estágios MSE final por restart 1,7913e-4 /
1,7894e-4 / 1,7906e-4 / 1,7828e-4 (o finalista guloso era o
restart 3, também o melhor final — a seleção acertou); 4 estágios
1,5435e-5 / 1,5451e-5 / 1,5502e-5 / 1,5473e-5 (baseline era o
melhor final, mas o melhor guloso era o restart 1 — seleção só
gulosa sem guarda teria entregue pior que o baseline; a guarda
evitou isso ao custo do segundo pipeline final).

Ponderado (009, protótipo 256x256, momentos sintéticos heterogêneos
`exp(N(0,1))` seed 1, treino/beam/par ponderados, mesma
configuração): distorção ponderada 3,1344e-4 → 3,0913e-4
(−1,37%, 2 estágios) e 3,0323e-5 → 3,0150e-5 (−0,57%, 4
estágios), a ~2,7x/~3,2x o tempo do baseline nesta VM. Escala
menor que o benchmark plain; leitura é só de sinal, não comparável
direto com os números 512.

Leitura honesta: o ganho plain é pequeno e intermitente (−0,47%
em 2 estágios, 0% em 4) por 2,2x–3,4x o tempo de encode — mais
caro que o esperado, porque encode guloso + medição por restart
não são baratos em 4 estágios e a fase 2 paga dois pipelines
finais. Em pesos i.i.d. sintéticos a variância entre restarts é
pequena; pesos reais têm estrutura (correlação, outliers, escala
por canal) que pode ampliar ou apagar essa variância, e nada aqui
mede tensor real, ativações reais ou escala 4096 (T007, G0). O
que fica comprovado: multi-restart com finalista nunca entrega
pior que o baseline na mesma taxa em sintético, captura o ganho
quando um restart vence (plain 2 estágios, ponderado 2/4) e a
guarda é necessária (caso 4 estágios). Não comprovado: que o
custo de encode se pague em modelo real ou em escala — como
padrão de pipeline, não se justifica com estes números; como
opção de encoder quando encode é offline e barato perto do uso,
fica disponível e guardada.

Testes: `tests/test_multirestart_training.py` (9 testes: guarda vs
baseline 2/4 estágios, melhora estrita onde restart vence,
`restarts=1` idêntico ao baseline, `pair_passes=0`, ponderado,
determinismo, kernel vs referência, validação, smoke do
benchmark). Suíte completa: 186 testes, OK
(177 anteriores + 9).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 3-opt/shortlist adaptativa,
beam-joint por restart.
