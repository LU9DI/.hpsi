# Feature 018 — Pair↔centers alternation (pair-joint), 1–2 stages

Origin: open item in the Feature 016 converge ("pure refit for
1–2 stages") and the symmetric gap that 016 closed for ≥3
stages. Beam-joint (012) refits centers for beam codes;
pair (013) re-optimizes codes over frozen centers; triple-joint (016)
alternates triple↔refit but returns the input
unchanged with fewer than 3 stages. With 2 stages, no function
refits the centers for the codes already refined by pair: joint
008 refits, but recodes greedily and the guard returns the
input when that loses the pair gain. With 1 stage, there is no pair:
the code step is exact recoding (nearest center,
weighted with moments 009) over the refit centers — Lloyd iteration over
the whole `w`, not over the training sample.

Synthetic prototype (seed 7, training `sample_size=16384,
iterations=10`, beam 8, beam-joint 2 passes, pair shortlist 16):
512x512, 2 stages, over beam-joint+pair (MSE 1,7017e-4):
refit-only 1,6895e-4 (−0,72% relative), pair→refit→pair
1,6865e-4 (−0,89%); joint 008 over beam+pair returned the input
unchanged. 1 stage, over beam-joint (6,0810e-4):
refit→recoding 6,0635e-4 (−0,29%). 256x256/2 stages:
−1,29% relative over beam-joint+pair. No real fixture (D-15 G0
remains blocked; no synthetic fixture substitutes for that gate),
no format change, no D1–D5 decision (Feature 007 untouched) and
no lineage decision: same `AdditiveRepresentation`, same
stages/K/dim and bytes; kernels do not change. Centers change value
(fp16, same shape/bytes) — that is the point of the feature. Does not duplicate the adaptive
shortlist (Feature 017, PR 15 merged from another front; this
feature was born as 017 and was renumbered to 018 in the rebase).

## Requirements

- FR-001: `refine_additive_pair_joint(w, rep, passes=1,
  shortlist=16, moments=None)` runs, per pass: code refinement
  over the incumbent — pair (013) if `stages >= 2`,
  exact recoding (`encode_additive` /
  `encode_additive_weighted`) if `stages == 1` —; sequential
  center refit for the resulting codes
  (`_refit_additive_centers`, 012, weighted mean with `moments`,
  009); new code refinement over the refit centers.
  The intermediate refit-only candidate is also evaluated.
- FR-002 (guard): a pass is only accepted if the best measured candidate
  (weight MSE, or weighted distortion with `moments`) is
  strictly lower than the incumbent; otherwise it stops and returns the
  incumbent. Result never worse than the input; extra passes
  never hurt. Default `passes=1`, as in 016.
- FR-003: Rate unchanged (same codes/codebooks shapes/bytes);
  kernels 003/005 consume them unchanged. Holds for any
  `stages >= 1`; for ≥3 stages triple-joint (016) remains
  the strongest measured alternation — this function does not replace it.
- FR-004: Deterministic (no RNG). Full validation before
  refining (codec pattern): `passes >= 1`, `shortlist` in
  `1..MAX_CODEBOOK_K`, `rep` is an `AdditiveRepresentation` with shape
  == `w`, `moments` valid.
- FR-005 (disclosed cost): encoder-only. Per pass, 2x the cost of
  pair (013) — or 2 exact recodings with 1 stage — plus a
  refit `O(stages * m * n)` with dense fp32 copies (008/012/013/016
  discipline).
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature018.py`, same rate, ladder beam+pair →
  beam-joint+pair (best existing composition at 1–2 stages) →
  +pair-joint 1 and 2 passes, and the joint 008 alternative over the same
  point, 1 and 2 stages; recorded at 4096x4096 (the script's default
  size), with 256/512 prototypes in the spec. No real-tensor
  claim.

## Clarifications

- Does not recode with beam (012 remains orthogonal and composes before);
  does not train new codebooks nor change K/dim/stages.
- Adaptive shortlist and 4-opt remain deferred (016 evidence);
  beam-joint per restart remains open.
