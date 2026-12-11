# Feature 006 — Tasks

- [x] T001 Spec, clarifications, plan, checklist, analyze
- [x] T002 `ScaledCodebookRepresentation`, `fit_group_scales`,
      `normalize_groups`, `scaled_codebook_lookup_kernel`,
      `decode_scaled_reference` in `hpsi/codec.py`
- [x] T003 Benchmark CLI (unscaled vs scaled post-hoc vs scaled
      normalized vs INT2, interleaved, Feature 003 protocol, group
      sensitivity) writing JSON + Markdown at 4096×4096
- [x] T004 Unit tests: scaled kernel vs decoded reference (post-hoc
      and normalized, batch 1), MSE monotonicity of fitted scales,
      zero-group handling, allocation ceiling, benchmark smoke
- [x] T005 Converge report with measured numbers and AC verdict
