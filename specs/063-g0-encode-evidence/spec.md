# Feature 063 — G0 practical-encode evidence (synthetic)

Origin: D-15 G0 not approved; package 062 measured decode/prefill/bytes/RSS
without encode. This slice measures the stack's real encode (train_scaled_additive
dim2/group128/stages2, moments^0.5 from synthetic calibration) on the three
distinct 410m shapes and extrapolates to 24 layers (96×1024²,
24×4096×1024, 24×1024×4096), with relative reconstruction error and RSS.
Synthetic data does NOT approve G0 or replace a real artifact/perplexity.

## AC
- AC-001 encode of each shape completes and rel err < 0.2 (synthetic Gaussian).
- AC-002 per-shape times, whole-model extrapolation, and RSS in
  benchmarks/results/feature063.{json,md}, G0 NOT approved explicitly.
