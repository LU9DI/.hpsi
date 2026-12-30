# Feature 025 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` gains
  `triple_joint_passes: int = 0` and `triple_shortlist: int = 8`
  (validated before training). In the `final` helper, after the pair,
  `refine_additive_triple_joint` when `triple_joint_passes >= 1`,
  with the same `moments`. `triple_joint_passes=0` does not touch
  the 022 path.
- `tests/test_triple_joint_multirestart.py`: default bit for bit vs
  the manual 022 pipeline, `restarts=1` triple-joint identical to
  the manual single pipeline, guard vs 1 restart and vs triple0 (same
  multi-restart), no-op below 3 stages, determinism,
  weighted with guard, validation, benchmark smoke test.
- `benchmarks/feature025.py`: 3/4-stage ladder, mixed mr4
  joint1 triple-joint0 vs triple-joint1, report in
  `benchmarks/results/feature025.{json,md}` without touching old ones.
- `docs/ideas-inventory-2026-12-11.md`: feature update.
