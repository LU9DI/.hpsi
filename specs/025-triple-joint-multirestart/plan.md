# Feature 025 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` ganha
  `triple_joint_passes: int = 0` e `triple_shortlist: int = 8`
  (validados antes de treinar). No helper `final`, depois do par,
  `refine_additive_triple_joint` quando `triple_joint_passes >= 1`,
  com o mesmo `moments`. `triple_joint_passes=0` não toca o
  caminho da 022.
- `tests/test_triple_joint_multirestart.py`: default bit a bit vs
  pipeline manual 022, `restarts=1` triple-joint idêntico ao
  pipeline único manual, guarda vs 1 restart e vs triple0 (mesmo
  multi-restart), no-op abaixo de 3 estágios, determinismo,
  ponderado com guarda, validação, smoke do benchmark.
- `benchmarks/feature025.py`: escada 3/4 estágios, mr4 misto
  joint1 triple-joint0 vs triple-joint1, relatório em
  `benchmarks/results/feature025.{json,md}` sem tocar antigos.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature.
