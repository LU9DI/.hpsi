# Feature 017 — Converge

Renumerada de 016 para 017: a Feature 016 (triple-joint, PR #13) mergeou em paralelo; o converge dela lista shortlist adaptativa como prototipada sem evidência a favor — a medição abaixo é a evidência, sobre beam+par+triplo. Implementado conforme spec: `adaptive` em
`refine_additive_triples` (tiers 11/6 p/ orçamento 8, 7/4 p/ 6;
média de candidatos 689/222 vs 729/343 do fixo), guarda FR-002,
momentos 009, default `False` reproduz a 015 (suíte da 015 verde
sem alteração). Representação/taxa/kernels inalterados; D-15 G0
intacto, sem fixture sintético como gate.

Protótipo 256x256 sintético (treino `sample_size=8192,
iterations=8`): 3 estágios beam+par 8,5762e-5 → fixo 8 8,5712e-5,
adaptativo 8 8,5701e-5, adaptativo 6 8,5726e-5; 4 estágios
2,4124e-5 → fixo 8 2,4108e-5, adaptativo 8 2,4082e-5,
adaptativo 6 2,4109e-5.

Medição 512x512 (script `benchmarks/feature017.py`, pasta
separada): gaussiana i.i.d. `generate_matrix(512, 512, seed=7)`,
treino `sample_size=16384, iterations=10`, beam 8, par 1 passe
shortlist 16, triplo 1 passe, batch held-out 64, tempos
cumulativos de uma execução nesta VM compartilhada (ruidosos):

| Estágios | Pipeline | MSE de pesos | vs beam+par | Encode |
|---|---|---|---|---|
| 3 | beam+par | 5,1907e-5 | — | 42,70 s |
| 3 | +triplo fixo 8 | 5,1848e-5 | −0,11% | 48,59 s |
| 3 | +triplo adaptativo 8 | 5,1809e-5 | −0,19% | 47,81 s |
| 3 | +triplo adaptativo 6 | 5,1853e-5 | −0,10% | 46,41 s |
| 4 | beam+par | 1,5435e-5 | — | 47,13 s |
| 4 | +triplo fixo 8 | 1,5377e-5 | −0,38% | 61,42 s |
| 4 | +triplo adaptativo 8 | 1,5347e-5 | −0,57% | 64,04 s |
| 4 | +triplo adaptativo 6 | 1,5377e-5 | −0,38% | 59,49 s |

Mesmos bytes dentro de cada contagem de estágios (3,384
bits/peso em 3; 4,509 em 4). Leitura: pelo mesmo orçamento médio
de candidatos, realocar para o quartil de maior resíduo compra
~1,5–1,7x o ganho do triplo fixo (−0,19%/−0,57% vs −0,11%/−0,38%);
e o adaptativo 6, com ~30% dos candidatos do fixo 8 (222 vs 729
médios), empata o MSE dele nos dois estágios. Held-out rel. L2
acompanha em 4 estágios (0,08860 → 0,08835 adaptativo 8) e fica
estável em 3 (0,16268). Latência de kernel é a mesma
representação; medianas variam por ruído — nenhum ganho de kernel
é alegado.

Honesto: pesos i.i.d. sintéticos têm cauda de resíduo bem
comportada; pesos reais estruturados podem ampliar ou apagar o
efeito, e nada aqui mede tensor real ou escala 4096 (T007, G0).
Comprovado: alocação por resíduo domina largura fixa em
MSE/candidato neste sintético, com guarda nunca-pior-que-entrada.
Não comprovado: transferência para modelo real. Default segue
fixo (015); adaptativo é opção explícita do encoder offline.

Testes: `tests/test_adaptive_shortlist.py` (9 testes: guarda 3/4
estágios, melhora estrita, adaptativo ≤ fixo no fixture,
orçamento 6, ponderado, `stages<3`, determinismo, validação,
smoke do benchmark). Suíte completa OK; contagem estática de
métodos de teste: 213 (204 anteriores + 9 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint por
restart, tiers adaptativos também no par (013).
