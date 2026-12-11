# Feature 003 — Analyze

Consistency check before implementation:

- Constitution #1/#2 vs FR-005: additive kernel is group-slab direct
  compute; only an `m × dim` slab exists at a time. Encoder-side dense
  residual copies are offline conversion, explicitly out of the kernel
  path (spec clarifications).
- Constitution #3 vs FR-006/007/008: sizes from real container files,
  effective bits/weight from measured bytes, baselines re-measured in-run,
  environment recorded.
- Constitution #4: codec parameters declared — dim 4 / dim 8, K=256, fp16
  codebooks, greedy residual training seeds, refinement passes, fp32
  accumulation.
- Feature 001 contract: no format change; codes/codebooks stored as raw
  tensors (3D shapes are already supported by the v0 directory).
- Feature 002 reuse: matrix, splits, INT baselines, k-means, kernel stats
  and benchmark helpers are shared, so the only new variables are the
  variants themselves.
- Gap accepted: greedy residual VQ + coordinate refinement is weaker than
  jointly trained additive quantization; if it loses at equal rate, joint
  training is a distinct follow-up, not a silent upgrade of this result.
- Gap accepted: synthetic Gaussian weights; results do not transfer to
  real-model quality. Stated in spec clarifications and results file.
- Sequence change vs README: lookup deferred until rate–distortion is
  settled; recorded in plan.md deviations.
