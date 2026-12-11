# Feature 009 — Plan

- `hpsi/codec.py`: `diagonal_moments`, `_check_moments`,
  `_weighted_labels`, `train_codebook_weighted`,
  `encode_codebook_weighted`, após `encode_codebook`. Mesma
  semeadura/amostragem de `train_codebook` para comparabilidade.
  Atribuição em chunks; distorção ponderada via
  `sum a x^2 - 2 (a x) C^T + a (C^2)^T`.
- `tests/test_activation_calibration.py`: ganho held-out sintético,
  momentos uniformes, determinismo, validação, mesma taxa/kernel.
- Sem benchmark novo nem artefato: medição em escala de teste no
  converge, rotulada sintética.
