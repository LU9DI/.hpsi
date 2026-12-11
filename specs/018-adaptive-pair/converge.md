# Feature 018 — Converge

Implementado conforme spec: `adaptive` em
`refine_additive_pairs` (tiers 24/12 p/ orçamento 16, 18/9 p/ 12;
média de candidatos 283/165 vs 289 do fixo 16), guarda FR-002,
momentos 009, default `False` reproduz a 013 (suíte da 013 verde
sem alteração). Representação/taxa/kernels inalterados; D-15 G0
intacto, sem fixture sintético como gate.

Protótipo 256x256 sintético (treino `sample_size=8192,
iterations=8`): beam 3 estágios 8,5984e-5 → fixo 16 8,5762e-5,
adaptativo 16 8,5730e-5, adaptativo 12 8,5765e-5; 4 estágios
2,4241e-5 → fixo 16 2,4124e-5, adaptativo 16 2,4110e-5,
adaptativo 12 2,4129e-5. Em 2 estágios o efeito é desprezível
(adaptativo 16 −0,002% vs fixo 16).

Medição 512x512 (script `benchmarks/feature018.py`, pasta
separada): gaussiana i.i.d. `generate_matrix(512, 512, seed=7)`,
treino `sample_size=16384, iterations=10`, beam 8, par 1 passe,
batch held-out 64, tempos cumulativos de uma execução nesta VM
compartilhada (ruidosos; o beam+par fixo reproduz os MSE da
Feature 017, 5,1907e-5/1,5435e-5):

| Estágios | Pipeline | MSE de pesos | vs beam | Encode |
|---|---|---|---|---|
| 3 | beam | 5,2178e-5 | — | 30,98 s |
| 3 | +par fixo 16 | 5,1907e-5 | −0,52% | 39,78 s |
| 3 | +par adaptativo 16 | 5,1890e-5 | −0,55% | 40,98 s |
| 3 | +par adaptativo 12 | 5,1925e-5 | −0,48% | 38,56 s |
| 4 | beam | 1,5546e-5 | — | 45,48 s |
| 4 | +par fixo 16 | 1,5435e-5 | −0,71% | 54,00 s |
| 4 | +par adaptativo 16 | 1,5423e-5 | −0,79% | 56,47 s |
| 4 | +par adaptativo 12 | 1,5438e-5 | −0,69% | 56,23 s |

Mesmos bytes dentro de cada contagem de estágios (3,384
bits/peso em 3; 4,509 em 4). Leitura: pelo mesmo orçamento médio
de candidatos, realocar para o quartil de maior resíduo compra
MSE adicional sobre o par fixo (−0,03%/−0,08% vs fixo 16 em 3/4
estágios, ~6–11% a mais do ganho do passo de par); e o
adaptativo 12, com ~57% dos candidatos do fixo 16 (165 vs 289
médios), fica a +0,02–0,04% do MSE dele. Held-out rel. L2
acompanha em 3 estágios (0,16268 → 0,16264 adaptativo 16) e fica
estável em 4 (0,08860 fixo vs 0,08873 adaptativo 16 — ruído de
batch). Latência de kernel é a mesma representação; medianas
variam por ruído — nenhum ganho de kernel é alegado.

Honesto: pesos i.i.d. sintéticos têm cauda de resíduo bem
comportada; pesos reais estruturados podem ampliar ou apagar o
efeito, e nada aqui mede tensor real ou escala 4096 (T007, G0).
Comprovado: alocação por resíduo domina largura fixa em
MSE/candidato também no par, neste sintético, com guarda
nunca-pior-que-entrada. Não comprovado: transferência para modelo
real. Default segue fixo (013); adaptativo é opção explícita do
encoder offline.

Testes: `tests/test_adaptive_pair.py` (9 testes: guarda 3/4
estágios, melhora estrita, adaptativo ≤ fixo no fixture,
orçamento 12, ponderado, `stages<2`, determinismo, validação,
smoke do benchmark). Contagem estática de métodos de teste: 222
(213 anteriores + 9 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint por
restart, compor par adaptativo + triplo adaptativo (017) na
mesma escada e medir a interação.
