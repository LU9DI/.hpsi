# Feature 021 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` aceita
  `init="mixed"` além de `"forgy"`/`"kmeans++"` (validação própria
  antes de treinar; `_check_init` dos treinadores não muda, então
  `"mixed"` segue inválido fora do multi-restart). Helper interno
  `train(seed, init)` recebe o init do restart: par Forgy, ímpar
  k-means++ no misto; init único nos demais casos (020 bit a bit).
  Baseline (restart 0) do misto é Forgy, preservando a guarda.
- `tests/test_mixed_init_multirestart.py`: `restarts=1` misto
  idêntico ao pipeline Forgy de 1 restart, guarda vs Forgy,
  determinismo, ponderado com guarda, validação (incl. `"mixed"`
  rejeitado no treinador simples), smoke do benchmark.
- `benchmarks/feature021.py`: escada 2/4 estágios, multi-restart 4
  Forgy vs 4 k-means++ vs 4 misto vs 2 misto, relatório em
  `benchmarks/results/feature021.{json,md}` sem tocar resultados
  antigos.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature.
