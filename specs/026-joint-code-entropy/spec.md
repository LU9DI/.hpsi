# Feature 026 — joint entropy across stages (diagnostic)

Origin: open item from the Feature 023 converge ("joint entropy
across stages"). 023 measured only marginals and disclosed that the independent
floor ignores correlation across stages (joint entropy
<= sum of marginals). The natural next step from 025 (triple-joint
on 024's real tensor) and 4096 scale remain open, but the full
multi-restart pipeline on the 512x2048 tensor would cost far more than the
single 55–138 s encode measured in 024; this round takes the smallest
executable item from the converge. Read-only diagnostic, no
format/rate/kernel change, no D1–D5 or lineage decision.
Labeled synthetic benchmark; D-15 G0 remains NOT approved and no
synthetic fixture replaces the gate.

## Requirements

- FR-001: `joint_code_usage_stats(rep)` in `hpsi/codec.py`, only
  `AdditiveRepresentation` (revalidated; another type -> `ValueError`).
  For each pair of adjacent stages it returns: samples, occupied/total
  joint bins (K^2), marginal entropies, plug-in joint
  entropy, conditional entropy H(s+1|s), plug-in and Miller–Madow-corrected
  mutual information.
- FR-002: Bias disclosed, not hidden: the plug-in estimator
  underestimates joint entropy (and overestimates MI) when samples
  are few relative to K^2 bins. The Miller–Madow correction
  `(m-1)/(2*N*ln2)` (m = occupied bins) is reported alongside the
  raw value; corrected MI can go negative (no clamp) —
  reading: no evidence of correlation above the bias. The correction
  is a first-order approximation, not a guarantee in the sparse regime.
- FR-003: Honest aggregates: independent floor (023), adjacent
  Markov-chain floor `H(s0) + sum H(s+1|s)`, raw and
  corrected, in bits/weight, and the potential extra gain from adjacent
  joint coding (= sum of MIs). It ignores non-adjacent
  dependence, codebook/index/entropy-model overhead, and
  random-access cost: a diagnostic, not a format promise.
  Single stage: no pairs, chain floor = independent floor.
- FR-004: Read-only, deterministic, O(codes) per pair and
  O(K^2) counting memory; off the kernel path. Alignment
  across stages uses the same position in the stored codes
  (identical internal transpose per stage).
- FR-005: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature026.py`, 1024x1024 (4x codes/stage vs 023,
  to reduce bias relative to the K^2 bins), greedy k-means++ +
  beam, 2 and 4 stages, same rate; deterministic shuffle
  baseline (permutation of the next stage's codes) as an
  empirical check of plug-in MI bias. No real claim.

## Clarifications

- Positive adjacent MI does not authorize joint entropy
  coding: format, context model, and random access
  would require their own spec with a real tensor (G0).
- Correlation in synthetic i.i.d. Gaussian data does not imply correlation
  in structured real weights, and vice versa.
