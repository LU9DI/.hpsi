# Feature 021 — Mixed init per restart in multi-restart

Origin: open item from the Feature 020 converge ("mixed init per
restart"). 020 composed a single `init` with all the 014 restarts:
Forgy in all or k-means++ in all. Hypothesis to measure, not assumed:
alternating the two inits across restarts buys diversity of local
optima that a single init does not buy, at the same number of restarts and the
same rate — or, conversely, dilutes the better init and loses to the
pure one. No real fixture (D-15 G0 remains blocked; no synthetic
fixture replaces that gate), no format change, no D1–D5
decision (Feature 007 untouched) and no lineage decision: same
representation, same stages/K/dim and bytes; kernels do not change.
The default remains Forgy, reproducing 014/020 exactly.

## Requirements

- FR-001: `init="mixed"` in `train_additive_multirestart`: even
  restart `r` trains with Forgy, odd `r` with k-means++ (019), in the
  plain and moment-weighted (009) variants. Single-codebook
  trainers keep rejecting `"mixed"` (it is not a center init,
  it is a policy across restarts).
- FR-002: Mixed restart 0 is Forgy, so the 014 guard
  compares against the 1-restart Forgy pipeline: the mixed result
  is never worse than that pipeline, at the same rate. No guard
  against pure k-means++ is promised: mixed may lose to it
  and that is measured, not hidden. `restarts=1` with `"mixed"` is
  exactly the 1-restart Forgy pipeline.
- FR-003: Deterministic given the seeds (same
  `seed + r * 10007` derivation as 014; only each restart's init alternates).
  `init="forgy"`/`"kmeans++"` reproduce 020 exactly.
- FR-004: Validation before training: `init` outside
  `{"forgy", "kmeans++", "mixed"}` raises `ValueError`; other
  014/020 validations intact.
- FR-005 (disclosed cost): encoder-only. 014/020 cost with the
  k-means++ initialization `O(k * sample_size * dim)` only on odd
  restarts; no extra final pipeline.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature021.py`, same rate, multi-restart 4 Forgy vs
  4 k-means++ vs 4 mixed vs 2 mixed, 2 and 4 stages. No real-tensor
  claim.

## Clarifications

- Changing the default would require evidence across more seeds/scales and a real
  tensor (G0); out of scope.
- Measuring k-means++/mixed under beam-joint/triple-joint remains open
  (019/020); this feature does not touch those pipelines.
