# Feature 022 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` gains
  `joint_passes: int = 0` (validated before training). In the `final`
  helper, between beam and pair, `refine_additive_beam_joint` when
  `joint_passes >= 1`, with the same `beam_width`/`moments`.
  `joint_passes=0` does not touch the 021 path.
- `tests/test_beam_joint_multirestart.py`: default bit for bit vs the
  manual 021 pipeline, joint `restarts=1` identical to the single manual
  pipeline, guard vs 1 restart (mixed+joint), determinism, weighted
  with guard, validation, benchmark smoke.
- `benchmarks/feature022.py`: 2/4-stage ladder, mixed mr4 joint0
  vs mixed mr4 joint1 vs Forgy mr4 joint1, report in
  `benchmarks/results/feature022.{json,md}` without touching old ones.
- `docs/ideas-inventory-2026-12-11.md`: feature update.
