# Feature 011 — Converge

Implementado: `encode_additive_beam` (beam search por subvetor sobre
codebooks existentes + refinamento por coordenadas + guarda de
distorção contra o encoder guloso, com variante ponderada por
momentos da Feature 009). Representação, taxa, kernels e formato
inalterados; nenhum arquivo de `benchmarks/results/` tocado e nenhum
número de benchmark alegado.

Medição sintética em escala de teste (não é benchmark; constituição
princípio 3): matriz gaussiana `generate_matrix(512, 512, seed=7)`,
codebooks gulosos `sample_size=16384, iterations=10`, refinamento de
2 passes nos dois caminhos, tempos de uma única execução nesta VM
compartilhada (ruidosos; razões são ordem de grandeza, não latência):

| Estágios | Encoder | MSE de pesos | vs guloso | Tempo encode |
|---|---|---|---|---|
| 2 | guloso+ref (003) | 1,9701e-4 | — | 0,43 s |
| 2 | beam 4 | 1,8154e-4 | −7,85% | 1,94 s (4,5x) |
| 2 | beam 8 | 1,7938e-4 | −8,95% | 2,85 s (6,6x) |
| 2 | beam 16 | 1,7872e-4 | −9,28% | 4,66 s (10,9x) |
| 2 | joint (008) | 1,9104e-4 | −3,03% | 0,93 s (refino) |
| 2 | beam 8 sobre codebooks joint | 1,7559e-4 | −10,87% | 2,73 s |
| 4 | guloso+ref (003) | 2,1815e-5 | — | 0,91 s |
| 4 | beam 4 | 1,6792e-5 | −23,03% | 4,19 s (4,6x) |
| 4 | beam 8 | 1,5546e-5 | −28,74% | 7,59 s (8,3x) |
| 4 | beam 16 | 1,4813e-5 | −32,10% | 12,64 s (13,9x) |

Tempos do beam incluem o encode guloso da guarda. Mesmos bytes de
codes/codebooks em todas as linhas (2 estágios: 65.536 + 8.192;
4 estágios: 131.072 + 16.384). O MSE foi idêntico nas três variantes
de pontuação/seleção testadas durante o desenvolvimento (direta,
expansão quadrática, partição), o que confere a implementação por
caminhos independentes.

Ponderado (009, mesmo `w`, 2 estágios, ativações sintéticas sigma=1,
momentos de calibração disjunta de 256 linhas, held-out disjunto de
256 linhas): distorção ponderada 5,9321e-5 (guloso) → 4,2729e-5
(beam 8, −27,97%); rel. L2 held-out 0,17596 → 0,14888; MSE de pesos
7,6768e-4 → 5,6446e-4 (aqui o beam melhora os dois, porque a busca
gulosa ponderada é um ótimo local pior; não é garantia geral).

Leitura honesta: o ganho é grande para a mesma taxa e cresce com os
estágios — o ótimo local guloso+refinamento é fraco em 4 estágios —
mas o custo de encoder é 4,5–8,3x o guloso em beam 4/8 nesta
referência Python, e beam 16 já mostra retorno decrescente em
2 estágios. Beam 4 captura a maior parte do ganho a metade do custo
do beam 8. Combina com o joint (008): beam sobre codebooks joint é
o melhor número da tabela. Nada aqui mede tensor real, ativações
reais ou escala 4096 (T005, G0); pesos i.i.d. sintéticos podem
superestimar ou subestimar o ganho em pesos reais. Capacidade
comprovada: busca de encoder melhor na mesma taxa, em sintético.
Não comprovado: valor em modelo real e custo aceitável em escala.

Testes: `tests/test_beam_additive.py` (9 testes: monotonicidade
2/4 estágios, melhora estrita, beam 1 ≈ guloso, 1 estágio, sem
refinamento guardado, ponderado, determinismo, kernel vs
referência, validação).

Segue aberto: rate-distortion real e escala 4096 (G0/custo),
beam no treino de codebooks, integridade/descritor atrás de D1–D5
(Feature 007), lookup por linhas atrás da decisão de linhagem.
