# Feature 020 — k-means++ init composed with multi-restart

Origin: an open item from Feature 019's converge ("compose `init` with
multi-restart (014)"). 019 exposed `init="kmeans++"` in the trainers
but not in `train_additive_multirestart` (014), which is precisely the
pipeline that pays for whole restarts against an initialization local
optimum. Hypotheses to measure, not assumed: (a) at the same number
of restarts, k-means++ delivers lower MSE than Forgy; (b) k-means++
with half the restarts ties or beats Forgy with double (a better init
would buy restarts). No real fixture (D-15 G0 remains
blocked; no synthetic fixture substitutes for that gate), no
format change, no D1–D5 decision (Feature 007 untouched), and no
lineage decision: same representation, same stages/K/dim and
bytes; kernels do not change. The default remains Forgy, reproducing 014
exactly.

## Requirements

- FR-001: `init` in `train_additive_multirestart`, passed through to
  all restarts (baseline included), in the plain and
  moment-weighted (009) variants. `init="forgy"` (default) reproduces
  Feature 014 exactly; `restarts=1` with any `init` is
  exactly the 1-restart beam+pair pipeline with that `init`.
- FR-002: 014's guard now compares against the baseline with the
  same `init`: the result is never worse than the 1-restart
  pipeline with the same initialization, at the same rate. No guard
  across different inits is promised: k-means++ may lose to
  Forgy (019's FR-002), and that is measured, not hidden.
- FR-003: Deterministic given the seeds (same
  `seed + r * 10007` derivation as 014; only each restart's initial-center
  choice changes with `init`).
- FR-004: Validation before training: `init` outside
  `{"forgy", "kmeans++"}` raises `ValueError`; 014's other validations
  intact.
- FR-005 (disclosed cost): encoder-only. 014's cost plus the
  `O(k * sample_size * dim)` initialization per restart/stage from
  019; no extra final pipeline.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature020.py`, same rate, multi-restart 4 Forgy vs
  4 k-means++ vs 2 k-means++, 2 and 4 stages. No real-tensor
  claim.

## Clarifications

- Changing the default (init or restarts) would require evidence across
  more seeds/scales and a real tensor (G0); out of scope.
- Measuring k-means++ under beam-joint/triple-joint remains open (019).
