# Feature 028 — Plan

- Codec em `hpsi/codec.py`: `moments_power` em
  `train_scaled_additive`; otimizações internas em
  `_initial_centers`, `train_codebook(_weighted)`,
  `_weighted_labels`, `_nearest_codes`, `encode_codebook`,
  `encode_additive(_weighted)`; kernels novos ao lado do lookup 027.
- Benchmark `benchmarks/feature028.py` reusa o forward/BPE/fixture
  do `feature027.py` (import), variantes dim/momentos e kernel
  híbrido vs lookup vs INT4 vs denso.
- Testes `tests/test_feature028.py` (unittest, sem modelo).
