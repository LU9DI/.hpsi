# Feature 019 — Converge

Implementado conforme spec: `init="kmeans++"` (D² sampling,
ponderado por momentos na variante 009) em `train_codebook`,
`train_codebook_weighted`, `train_additive_codebooks` e
`train_additive_codebooks_weighted`, via helper
`_initial_centers`. Default `init="forgy"` reproduz o treino
histórico exatamente (teste de igualdade bit a bit). Representação,
taxa e kernels inalterados; D-15 G0 intacto, sem fixture sintético
como gate. Não duplica as frentes 018 em curso (pair-joint e
shortlist adaptativa no par); se uma delas renumerar para 019 no
merge, esta renumera no rebase.

Benchmark sintético registrado em
`benchmarks/results/feature019.md` (script
`benchmarks/feature019.py`, pasta separada): matriz gaussiana
i.i.d. `generate_matrix(512, 512, seed=7)`, treino
`sample_size=16384, iterations=10`, beam 8, par 1 passe
shortlist 16, batch held-out 64, tempos cumulativos de uma
execução nesta VM compartilhada (ruidosos):

| Estágios | Pipeline | MSE de pesos | vs Forgy | Held-out rel. L2 |
|---|---|---|---|---|
| 2 | beam+par, Forgy 10 it | 1,7913e-4 | — | 0,30134 |
| 2 | beam+par, k-means++ 10 it | 1,7862e-4 | −0,29% | 0,30209 |
| 2 | beam+par, k-means++ 5 it | 1,8091e-4 | +0,99% | 0,30333 |
| 4 | beam+par, Forgy 10 it | 1,5435e-5 | — | 0,08860 |
| 4 | beam+par, k-means++ 10 it | 1,5363e-5 | −0,46% | 0,08876 |
| 4 | beam+par, k-means++ 5 it | 1,5510e-5 | +0,49% | 0,08950 |

Mesmos bytes dentro de cada contagem de estágios (2,259
bits/peso em 2; 4,509 em 4). Protótipo 256x256
(`sample_size=8192`): 4 estágios −3,0% a favor do k-means++, 2
estágios +0,45% contra — ganho intermitente por escala/estágios.

Leitura honesta: nas mesmas iterações, k-means++ compra
−0,29%/−0,46% de MSE de pesos em 512x512, mas o held-out rel. L2
piora levemente nos dois casos (batch 64, ruído plausível —
reportado como está) e metade das iterações não paga: perde para
o Forgy de 10 iterações nos dois estágios. Não é troca de default
nem substituto do multi-restart (014); é opção de encoder com
ganho pequeno e intermitente em sintético i.i.d. Pesos reais
estruturados podem ampliar ou apagar o efeito, e nada aqui mede
tensor real ou escala 4096 (T007, G0). Comprovado: opção
determinística, compatível bit a bit no default, mesma taxa.
Não comprovado: transferência para modelo real ou sobrevivência
do ganho após beam-joint/triple-joint (centros reajustados).

Testes: `tests/test_kmeanspp_init.py` (7 testes: default idêntico
ao Forgy, determinismo, melhora no fixture 256/4 estágios,
ponderado, amostra degenerada, validação, smoke do benchmark).
Suíte completa OK; contagem estática de métodos de teste: 220
(213 anteriores + 7 novos).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
integridade/descritor atrás de D1–D5 (Feature 007), lookup por
linhas atrás da decisão de linhagem, 4-opt, beam-joint por
restart, compor `init` com multi-restart (014) e medir k-means++
sob beam-joint/triple-joint.
