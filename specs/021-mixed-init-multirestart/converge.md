# Feature 021 — Converge

Implementado conforme spec: `init="mixed"` em
`train_additive_multirestart` alterna Forgy (restart par) e
k-means++ (restart ímpar), plain e ponderado; baseline restart 0 é
Forgy, guarda contra o pipeline de 1 restart Forgy;
`restarts=1` misto é exatamente esse pipeline (teste de igualdade).
Treinadores de codebook único seguem rejeitando `"mixed"`.
Default e inits puros reproduzem a 020 (o benchmark abaixo
reproduz os MSE da 020: 1,7828e-4/1,7799e-4 e 1,5435e-5/1,5100e-5).
Representação, taxa e kernels inalterados; D-15 G0 intacto, sem
fixture sintético como gate.

Benchmark sintético registrado em
`benchmarks/results/feature021.md` (script
`benchmarks/feature021.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, par 1 passe
shortlist 16, batch held-out 64, tempos cumulativos de uma
execução nesta VM compartilhada (ruidosos):

| Estágios | Pipeline | MSE de pesos | vs mr4 Forgy | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | multi-restart 4, Forgy | 1,7828e-4 | — | 0,30182 | 45,1 |
| 2 | multi-restart 4, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 51,1 |
| 2 | multi-restart 4, misto | 1,7799e-4 | −0,16% | 0,30311 | 44,9 |
| 2 | multi-restart 2, misto | 1,7799e-4 | −0,16% | 0,30311 | 35,6 |
| 4 | multi-restart 4, Forgy | 1,5435e-5 | — | 0,08860 | 76,4 |
| 4 | multi-restart 4, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 67,8 |
| 4 | multi-restart 4, misto | 1,5100e-5 | −2,17% | 0,08830 | 56,8 |
| 4 | multi-restart 2, misto | 1,5100e-5 | −2,17% | 0,08830 | 37,9 |

Mesmos bytes dentro de cada contagem de estágios (2,259
bits/peso em 2; 4,509 em 4). O misto empata exatamente o puro
k-means++ nos dois estágios — inclusive com 2 restarts (1 Forgy +
1 k-means++): nesta seed o restart vencedor já era um k-means++
entre os dois primeiros, o mesmo fato que fez mr2 empatar mr4 na
020. Ou seja, a hipótese de diversidade não ganhou nada sobre o
puro aqui; o que o misto comprova nesta seed é só não diluir o
vencedor, pagando metade das inicializações k-means++ (tempos de
encode menores que o puro nos dois estágios, mas ruidosos — ordem
de grandeza, não latência).

Leitura honesta: misto é opção guardada contra Forgy de 1 restart
que, nesta seed sintética, entrega o mesmo que k-means++ puro com
metade dos restarts k-means++; não é evidência de que alterne
melhor em outra seed/escala, nem troca de default. Held-out segue
o padrão da 020 (piora leve em 2 estágios, melhora em 4). Pesos
reais estruturados podem ampliar ou apagar o efeito, e nada aqui
mede tensor real ou escala 4096 (T006, G0). Comprovado: política
determinística, guarda preservada, mesma taxa. Não comprovado:
transferência para modelo real, vantagem de diversidade entre
seeds, sobrevivência sob beam-joint/triple-joint.

Testes: `tests/test_mixed_init_multirestart.py` (6 testes:
`restarts=1` misto idêntico ao Forgy, guarda vs Forgy,
determinismo, ponderado com guarda, validação incl. `"mixed"`
rejeitado no treinador simples, smoke do benchmark). Suíte
completa OK: 250 testes (244 na main ed8b17b + 6 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint por
restart, medir k-means++/misto sob beam-joint/triple-joint,
inicialização ciente de saída com covariância completa e
diagnóstico de entropia de códigos (ideias pesquisadas em
`docs/ideas-inventory-2026-12-11.md`).
