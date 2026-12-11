# Feature 018 — Plan

- `hpsi/codec.py`: `refine_additive_pair_joint` logo após
  `refine_additive_triple_joint` (016), reusando validação,
  distorções `_additive_mse`/`_additive_weighted_distortion`,
  `_refit_additive_centers` (012), o par (013) e, com 1 estágio,
  `encode_additive`/`encode_additive_weighted` — sem duplicar busca
  nem reajuste.
- `tests/test_pair_joint.py`: guarda vs melhor pipeline
  (beam-joint+par) e vs entrada em 1/2 estágios, melhora estrita,
  passes extras nunca piores, ponderado, determinismo, kernel vs
  referência, validação, smoke do benchmark.
- `benchmarks/feature018.py`: escada 1/2 estágios beam+par vs
  beam-joint+par vs +pair-joint (1/2 passes) vs +joint 008,
  relatório em `benchmarks/results/feature018.{json,md}` sem tocar
  resultados antigos.
