# Feature 017 — Plan

- `hpsi/codec.py`: parâmetro `adaptive` em
  `refine_additive_triples` (015); tiers 11/6 para orçamento 8
  dimensionados pela média de candidatos; loop de chunks por tier
  reusando score/guarda/chunk da 015. Default `False` = 015 exata.
- `tests/test_adaptive_shortlist.py`: guarda vs beam+par (3/4
  estágios), melhora estrita, adaptativo ≥ fixo em ganho no
  fixture de teste, ponderado, determinismo, `stages<3`,
  validação de `adaptive`, smoke do benchmark.
- `benchmarks/feature017.py`: escada 3/4 estágios beam+par vs
  triplo fixo 8 vs adaptativo 8 vs adaptativo 6, relatório em
  `benchmarks/results/feature017.{json,md}` sem tocar resultados
  antigos.
