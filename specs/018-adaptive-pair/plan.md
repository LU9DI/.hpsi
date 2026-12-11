# Feature 018 — Plan

- `hpsi/codec.py`: parâmetro `adaptive` em
  `refine_additive_pairs` (013); tiers 24/12 para orçamento 16
  dimensionados pela média de candidatos; loop de chunks por tier
  reusando score/guarda/chunk da 013. Default `False` = 013 exata.
- `tests/test_adaptive_pair.py`: guarda vs beam (3/4 estágios),
  melhora estrita, adaptativo ≥ fixo em ganho no fixture de teste,
  orçamento 12, ponderado, determinismo, `stages<2`, validação de
  `adaptive`, smoke do benchmark.
- `benchmarks/feature018.py`: escada 3/4 estágios beam vs par fixo
  16 vs adaptativo 16 vs adaptativo 12, relatório em
  `benchmarks/results/feature018.{json,md}` sem tocar resultados
  antigos.
