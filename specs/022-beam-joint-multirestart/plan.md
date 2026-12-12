# Feature 022 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` ganha
  `joint_passes: int = 0` (validado antes de treinar). No helper
  `final`, entre beam e par, `refine_additive_beam_joint` quando
  `joint_passes >= 1`, com o mesmo `beam_width`/`moments`.
  `joint_passes=0` não toca o caminho da 021.
- `tests/test_beam_joint_multirestart.py`: default bit a bit vs
  pipeline manual 021, `restarts=1` joint idêntico ao pipeline único
  manual, guarda vs 1 restart (misto+joint), determinismo, ponderado
  com guarda, validação, smoke do benchmark.
- `benchmarks/feature022.py`: escada 2/4 estágios, mr4 misto joint0
  vs mr4 misto joint1 vs mr4 Forgy joint1, relatório em
  `benchmarks/results/feature022.{json,md}` sem tocar antigos.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature.
