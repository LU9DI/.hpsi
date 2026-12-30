# Feature 023 — code-usage entropy diagnostic

Origin: researched idea recorded in
`docs/ideas-inventory-2026-12-11.md` ("Diagnóstico de entropia de
uso dos códigos" [code-usage entropy diagnostic], from entropy-constrained
VQ/RDVQ) and an open item from the Feature 021 converge. Entropy coding
of the codes would change the format and the kernel's random access — a
format decision, out of scope without its own spec. The subordinate and
safe step is only to measure: how much fixed rate (log2 K bits/code) is
wasted by the empirical usage distribution of each stage, and
how many centers are dead. Without a real fixture (D-15 G0 remains
blocked; no synthetic fixture substitutes for that gate), without a
format/rate/kernel change and without a D1–D5 decision (Feature 007
untouched): a pure diagnostic over already-validated representations.

## Requirements

- FR-001: `code_usage_stats(rep)` in `hpsi/codec.py` accepts
  `AdditiveRepresentation`, `CodebookRepresentation` and
  `ScaledCodebookRepresentation` (revalidated before measuring) and
  returns, per stage: total codes, used/dead centers,
  empirical entropy in bits/code, fixed ceiling log2 K, waste
  (ceiling − entropy) and perplexity 2^H. A type outside those three
  representations raises `ValueError`.
- FR-002: Honest aggregates: fixed rate and entropic floor in
  bits/weight (sum of the per-stage marginal entropies / dim) and the
  corresponding waste. The floor is that of independent per-stage
  entropy coding: it ignores correlation between stages
  (joint entropy ≤ sum of the marginals), codebook/index
  overhead and random-access cost — it is a wasted-rate diagnostic,
  not a format or compression promise.
- FR-003: Read-only and deterministic: does not mutate the
  representation, identical result on repeated calls and
  invariant to the codes' internal transposed layout (counting
  over all codes of the stage). Cost O(codes) per stage,
  memory O(K); off the kernel path.
- FR-004: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature023.py`, greedy training with k-means++ init (019) +
  beam encode (011), 2 and 4 stages, same rate; without pair
  refinement/multi-restart — the diagnostic is about the codes,
  not about the pipeline, and the encode cost on this VM does not pay
  for the full pipeline just to measure entropy, entropy/waste/dead
  centers per stage next to the MSE. No real-tensor claim.

## Clarifications

- Low entropy alone does not authorize entropy coding:
  format, random access and kernel would have to be redesigned and
  measured in their own spec, with a real tensor (G0).
- Dead centers in Gaussian synthetic do not imply dead
  centers in structured real weights.
