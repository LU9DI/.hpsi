# Feature 019 — Plan

- `hpsi/codec.py`: helper `_initial_centers` (Forgy exato atual /
  k-means++ com distorção opcionalmente ponderada) + `_check_init`;
  parâmetro `init="forgy"` em `train_codebook`,
  `train_codebook_weighted`, `train_additive_codebooks`,
  `train_additive_codebooks_weighted`. Default = comportamento
  atual bit a bit (mesma ordem de chamadas ao RNG no Forgy).
- `tests/test_kmeanspp_init.py`: default idêntico ao Forgy
  explícito, determinismo k-means++, melhora no fixture 512/4
  estágios reduzido, ponderado finito/determinístico, amostra
  degenerada, validação, smoke do benchmark.
- `benchmarks/feature019.py`: escada 2/4 estágios beam+par,
  treino Forgy 10 iterações vs k-means++ 10 vs k-means++ 5,
  relatório em `benchmarks/results/feature019.{json,md}` sem tocar
  resultados antigos.
