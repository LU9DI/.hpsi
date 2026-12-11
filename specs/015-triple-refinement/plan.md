# Feature 015 — Plan

- `hpsi/codec.py`: `refine_additive_triples` logo após
  `refine_additive_pairs` (013), reusando validação, distorções
  `_additive_mse`/`_additive_weighted_distortion` e a disciplina de
  chunk; score da trinca via resíduo após dois candidatos e produto
  interno com o terceiro (sem materializar candidatos somados).
- `tests/test_triple_refinement.py`: guarda vs beam+par (3/4
  estágios), melhora estrita onde protótipo mediu, `stages<3`
  inalterado, ponderado, determinismo, kernel vs referência,
  validação, smoke do benchmark.
- `benchmarks/feature015.py`: escada 3/4 estágios beam+par vs
  +par2 vs +triplo (shortlist 8), relatório em
  `benchmarks/results/feature015.{json,md}` sem tocar resultados
  antigos.
