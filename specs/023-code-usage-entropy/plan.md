# Feature 023 — Plan

- `hpsi/codec.py`: `code_usage_stats(rep)` após `error_metrics`
  (seção de métricas). Normaliza as três representações para uma
  lista de (códigos do estágio, K) — aditiva por estágio,
  codebook/escalada como estágio único — revalida via `_validate()`
  e conta com `np.bincount(..., minlength=K)`. Entropia em float64
  sobre probabilidades dos centros usados; agregados em bits/peso
  usando `rep.dim`. Nenhuma mudança em treino/encode/kernel.
- `tests/test_code_usage_entropy.py`: distribuições conhecidas
  (uniforme = log2 K, código único = 0, 50/25/25 = 1,5 bits),
  centros mortos, agregados aditivos, as três representações,
  tipo inválido, não-mutação/determinismo, smoke do benchmark.
- `benchmarks/feature023.py`: greedy k-means++ + beam em 2/4 estágios,
  relatório em `benchmarks/results/feature023.{json,md}` sem tocar
  resultados antigos.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature.
