# Feature 008 — Plan

- `hpsi/codec.py`: `_additive_mse` (chunked, encoder-side),
  `refine_additive_joint`, `train_additive_joint`, logo após
  `encode_additive`. Reusa `_nearest_codes` e a validação existente;
  nenhum kernel tocado.
- `tests/test_joint_additive.py`: monotonicidade, taxa, determinismo,
  kernel vs referência, validação.
- Sem benchmark novo: encode em 4096 já custa dezenas de segundos e
  um artefato em escala smoke seria enganoso; o converge registra a
  medição sintética em 512x512 com configuração exata, rotulada como
  escala de teste, não benchmark.
