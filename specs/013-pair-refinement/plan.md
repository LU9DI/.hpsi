# Feature 013 — Plan

- `hpsi/codec.py`: `refine_additive_pairs` logo após
  `train_additive_beam_joint`, reusando as guardas de distorção
  `_additive_mse` / `_additive_weighted_distortion`, `_check_moments`
  e o padrão de validação de `refine_additive_beam_joint` (012).
  Nenhum kernel, formato, reader ou writer tocado.
- Passo de par em chunks de subvetores com buffer de score limitado
  (~4M fp32): chunk = `min(8192, 4M // max(K, (shortlist+1)^2))`.
  Shortlist por `argpartition` das distâncias individuais (mesma
  disciplina da 011), índices ordenados, código vigente anexado por
  último. Score do par pela expansão
  `sum a (resid_i - B_j)^2 = sum a resid_i^2 - 2 (a resid_i) B_j^T +
  sum a B_j^2`, com `a = 1` sem momentos; nenhum tensor
  `(shortlist, shortlist, dim)` por subvetor além do chunk.
- Guarda medida por passe (FR-002): candidato do passe comparado ao
  melhor vigente; sem melhora (ou piora por arredondamento fp32 do
  score), para e devolve o melhor. Isso também limita o custo quando
  o 2-opt satura.
- `tests/test_pair_refinement.py`: monotonicidade vs greedy/beam/
  beam-joint (2/4 estágios), melhora estrita, passes e shortlist
  crescentes nunca piores, ponderado nunca pior na distorção
  ponderada, determinismo, kernel vs referência, 1 estágio,
  validação, smoke do benchmark.
- `benchmarks/feature013.py` (pasta separada, padrão B-08): mesma
  taxa e mesmos dados sintéticos da 012, escada beam -> beam+par e
  beam-joint -> beam-joint+par (2 e 4 estágios), com bytes de
  artefato via container, MSE, erro held-out, tempo de encode
  cumulativo e latência do kernel lookup. Rodado em escala sintética
  de teste (512); 4096 segue pendente por custo (T006). Pesos
  sintéticos i.i.d. ≠ tensor real: nenhum claim de modelo real.
