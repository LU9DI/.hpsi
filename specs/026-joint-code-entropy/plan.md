# Feature 026 — Plan

- `hpsi/codec.py`: `joint_code_usage_stats(rep)` após
  `code_usage_stats` (023). Contagem conjunta por par adjacente via
  `np.bincount(a*K+b, minlength=K*K)`; marginais reusam a mesma
  contagem 1-D da 023. Miller–Madow com bins ocupados. Nenhuma
  mudança em treino/encode/kernel/formato.
- `tests/test_joint_code_entropy.py`: pares conhecidos (estágios
  idênticos -> MI = H; grade independente -> MI = 0; estágio único
  sem pares), correção MM em caso calculável, agregados em cadeia,
  tipo inválido, não-mutação/determinismo, smoke do benchmark.
- `benchmarks/feature026.py`: adaptação do protocolo da 023 em
  1024x1024 + baseline de embaralhamento; relatório em
  `benchmarks/results/feature026.{json,md}` sem tocar resultados
  antigos.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature.
