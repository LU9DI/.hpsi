# Feature 020 — Plan

- `hpsi/codec.py`: parâmetro `init="forgy"` ao fim de
  `train_additive_multirestart` (compatível posicional), validado
  com `_check_init` antes de treinar e repassado no helper interno
  `train()` a `train_additive_codebooks` /
  `train_additive_codebooks_weighted`. Default = 014 bit a bit.
- `tests/test_multirestart_kmeanspp.py`: default idêntico ao Forgy
  explícito, `restarts=1` k-means++ idêntico ao pipeline manual,
  guarda vs 1 restart mesmo init, determinismo/diferença,
  ponderado com guarda, validação, smoke do benchmark.
- `benchmarks/feature020.py`: escada 2/4 estágios, multi-restart 4
  Forgy vs 4 k-means++ vs 2 k-means++, relatório em
  `benchmarks/results/feature020.{json,md}` sem tocar resultados
  antigos.
