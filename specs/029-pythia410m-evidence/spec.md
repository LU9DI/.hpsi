# Feature 029 — evidence on a larger model: Pythia-410m-deduped

Origin: Feature 028 (Pythia-70m) closed the gap at ~4 bits
(dim2/1 stage moments^0.5 PPL 6.60 vs INT4 8.79 at 4.135 bpw),
but D-15 G0 remains NOT approved without evidence on a larger model.

## Scope

- Larger free model, outside Git: `EleutherAI/pythia-410m-deduped`
  (Apache-2.0 license according to the Hugging Face API), FP16
  safetensors, size and SHA-256 checked and recorded in the result.
- Same protocol as 028: calibration 512 tokens and evaluation 512
  tokens on distinct texts (the same ones from 027/028), linears of
  all layers quantized, embeddings/norms/bias intact,
  sample_size 32768, iterations 10, group 128, k-means++.
- Variants: FP16 (reference), INT4 group 128, dim2/1 stage
  moments^0.5. Real bpw = artifact (codes+codebooks+scales;
  packed+scales in INT) × 8 / quantized weights. Also the model total
  with compressed linears and the rest in FP16.
- GPT-NeoX forward generalized by `config.json` (hidden, layers,
  heads, rotary_pct, parallel residual), validated by synthetic
  smoke and by plausible FP16 PPL; without depending on torch.
- Batch-1 kernel (and batch 64 in one shape) in the real 410m shapes
  — (3072,1024), (1024,1024), (4096,1024), (1024,4096) — hybrid
  dim2 vs INT4 vs dense FP32, timed without tracemalloc, peak
  measured separately (same method as 028, seeded synthetic weights).
- Process RSS peak recorded. No format/codec change, no cost, nothing
  deleted, no push/PR/merge in this round.

## Requirements

- FR-001: generic safetensors loader records size/SHA-256 and
  rejects a file diverging from the expected one when informed.
- FR-002: generalized forward checks against the 027 one on the 70m
  config (synthetic smoke with the same shape) and runs on the 410m config.
- FR-003: benchmark records PPL/NLL, real bpw, artifact, encode s,
  weight MSE, batch-1/64 kernel with peak, and maximum RSS.
- FR-004: synthetic smoke without a real model (CI/tests).

## Acceptance criterion

- AC-001: 410m numbers recorded even if dim2 falls behind
  INT4. G0 only changes with evidence of a heavy local model at very
  low cost — 410M/512 tokens is still intermediate evidence,
  not proof of a heavy model; the verdict must say so.
