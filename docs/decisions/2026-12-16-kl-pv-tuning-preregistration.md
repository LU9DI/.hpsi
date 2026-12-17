# KL/PV-tuning of codebooks — pre-registration (2026-12-16)

No GO declared; G9 not approved; FINAL_GO BLOCKED. This slice does
not move any gate criterion.

## Why this slice

Lazy loader (item 4 of the compression-beyond-3.5x next-slices list)
already landed as PR #138 (bounded block cache, main 4538da6), so
this is item 3: end-to-end KL/PV-tuning style fine-tune of codebooks
on calibration. Inventory check 2026-12-16: no KL/PV tuning existed
in `hpsi/`, `tests/` or `benchmarks/` (only the decision-doc list
entry). Hessian refit (`refine_codebooks_hessian`) is a different,
distortion-objective mechanism and is not repeated here.

## Mechanism

`hpsi/kl_tuning.py`: codes frozen, only codebook centers tuned by
deterministic full-batch Adam on mean KL(teacher_T || student_T)
over calibration inputs; student logits via the existing direct-
compute lookup kernel (dense=0, inference path unchanged). Center
gradients aggregate per input group into `m x dim` slabs; no
`m x n` matrix is materialized. Best-on-calibration centers
(fp16-rounded, as stored) are returned, so calibration KL cannot
regress. Same codes + same center shapes = identical artifact
bytes; compression ratio unchanged by construction.

## Gate (fixed before measurement)

Synthetic fixture only (`benchmarks/kl_pv_tuning_bench.py`, labeled
synthetic, never G0/model evidence): structured low-rank-plus-noise
teacher head 512x256, correlated inputs, 512 calibration rows,
512 fresh held-out rows, additive 2 stages/dim 8/K 256.

Pass requires ALL of: bytes identical; codes identical;
calibration KL improvement >= 0.01 (the gate stated in the
compression-beyond-3.5x decision doc); held-out KL improvement
> 0; held-out argmax agreement with teacher not worse.

A synthetic pass proves the mechanism and its invariants only.
Real-model application (alloc88 head/linears, CAL_B NLL >= 0.01,
fresh pooled <= 5%) remains a separate, larger-corpus slice; the
alloc89 lesson (CAL selection does not predict fresh slices) stands.

## Result

Recorded after the run in the PR body and bench JSON output; this
file's gate was not edited to fit the outcome.
