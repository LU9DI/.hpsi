# Feature 016 — Plan

- `hpsi/codec.py`: `refine_additive_triple_joint` logo após
  `refine_additive_triples` (015), reusando validação, distorções
  `_additive_mse`/`_additive_weighted_distortion`,
  `_refit_additive_centers` (012) e o próprio triplo (015) — sem
  duplicar busca nem reajuste.
- `tests/test_triple_joint.py`: guarda vs melhor pipeline
  (beam-joint+par+triplo) e vs entrada, melhora estrita, passes
  extras nunca piores, ponderado, `stages<3` inalterado,
  determinismo, kernel vs referência, validação, smoke do
  benchmark.
- `benchmarks/feature016.py`: escada 3/4 estágios beam+par vs
  beam-joint+par+triplo vs +triple-joint (1/2 passes) vs
  +triplo12, relatório em `benchmarks/results/feature016.{json,md}`
  sem tocar resultados antigos.
