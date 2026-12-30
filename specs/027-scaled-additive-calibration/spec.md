# Feature 027 — additive with per-group scales + calibration (cause of the perplexity)

Origin: whole-model measurement (Pythia-70m, canonical fixture
166,029,852 bytes, SHA-256 checked, outside Git) on 2026-12-12:
4-stage additive on the 24 linears gave PPL 379.8 against INT4 8.79 and
FP16 5.05 at the same nominal rate, despite competitive weight MSE
on one tensor (Feature 024). D-15 G0 remains NOT approved; this feature
attacks the cause, without approving G0.

## Diagnosis

The additive trained one global codebook per matrix, with no per-group
magnitude: rows/groups with RMS different from the matrix mean are
represented at the wrong scale. The INT baselines carry one fp16 scale
per (row, group of 128 columns). Feature 006 gave scales to the
1-stage VQ; the additive (003/005) never received them. Activation
calibration (009) existed for the additive, but alone it moved little
(PPL 379.8 → 268.9): the main cause is scale, not calibration.

## Scope

- `ScaledAdditiveRepresentation`: codes + codebooks + fp16 scales
  `(m, n/group)`, default group 128 (same overhead as INT:
  16/128 = 0.125 bit/weight).
- `train_scaled_additive`: per-group RMS normalization
  (moment-weighted with `moments`), optional clipping of normalized
  outliers, additive training/encode (weighted with `moments`),
  scales fitted by least squares against the original weight.
- `fit_additive_group_scales`: LS fit (optional weighted) over
  an existing additive representation, in row blocks.
- `scaled_additive_lookup_kernel`: lookup grouped by scale, without
  materializing the dense, one K×batch table at a time.
- Whole-model benchmark: Pythia-70m PPL vs FP16/INT2/INT4
  at the same rate (bpw with codes+codebooks+scales), memory and
  kernel speed, encode time. Calibration with text
  distinct from the evaluation text (512 tokens each).
- No format/container change, no cost, nothing deleted, model
  and tokenizer outside Git. Does not approve D-15 G0.

## Requirements

- FR-001: representation validates shapes/dtypes/group like the others;
  `artifact_bytes` counts codes+codebooks+scales.
- FR-002: LS scales never increase per-group distortion (before
  fp16 rounding); zero denominator → scale 1.0.
- FR-003: kernel checks against the reference decode (batch 1 and >1),
  `dense_weight_bytes_materialized = 0`, statistics recorded.
- FR-004: `moments` and `clip` validated deterministically; zero matrix
  does not break training/kernel.
- FR-005: benchmark records PPL/NLL, real bpw, artifact bytes,
  encode s, kernel latency and tracemalloc peak per variant;
  synthetic smoke without a model for tests.

## Acceptance criterion

- AC-001: whole-model PPL of the scaled additive (+calibration)
  remeasured against FP16/INT2/INT4 at the same rate, with numbers
  recorded even if it remains behind INT (a negative result is
  reportable). G0 only changes with evidence of running heavy models
  locally at very low cost — PPL of a 70M model, alone,
  does not approve G0.
