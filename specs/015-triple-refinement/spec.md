# Feature 015 — Triple refinement (3-opt) of additive codes

Origin: open item named in the converges of Features 013/014
("3-opt/adaptive shortlist", deferred). The pair (013) re-optimizes two
stages at a time over frozen centers; a second pair pass
saturates (synthetic 512x512 prototype, 4 stages: pair 1,54346e-5 →
pair2 1,54333e-5, −0,01%). Re-optimizing three stages jointly
escapes that pair local optimum. No real fixture (D-15 G0
remains blocked; no synthetic fixture substitutes for that gate),
no format change, no D1–D5 decision (Feature 007 untouched), and
no lineage decision: same `AdditiveRepresentation`, same
stages/K/dim and bytes; kernels do not change.

## Requirements

- FR-001: `refine_additive_triples(w, rep, passes=1, shortlist=8,
  moments=None)` visits, per pass, each stage triple
  `(s, t, u)` and, per subvector, chooses the best exact triple within
  the product of three shortlists: the `shortlist` centers of each
  stage with the lowest individual distortion against
  `subvector - contribution of the other stages`, plus the incumbent
  code (always a candidate). `shortlist >= K` is the exact triple
  optimum. Centers are never touched.
- FR-002 (guard): a pass is only accepted if the measured distortion (weight
  MSE, or weighted with `moments`, 009) does not worsen; otherwise it stops and
  returns the incumbent. The result is never worse than the input; extra
  passes never hurt. A distortion tie ends it (saturated).
- FR-003: Rate unchanged (same codes/codebooks shapes/bytes);
  kernels 003/005 consume it without change.
- FR-004: Deterministic (no RNG; ties by the first candidate
  in sorted shortlist order, incumbent last). Full validation
  before refining (codec pattern): `passes >= 1`,
  `shortlist` in `1..MAX_CODEBOOK_K`, `rep` shape == `w`,
  valid `moments`. `stages < 3` returns `rep` unchanged.
- FR-005 (disclosed cost): encoder-only. Per pass and triple,
  `O((m*n/dim) * (K*dim + shortlist**3))` plus dense fp32 copies
  of `w` (008/012/013 discipline); score buffers limited by an
  adaptive chunk (~4M fp32 elements). Default `shortlist=8`
  (729 candidates with the incumbent) because cost grows cubically;
  a larger shortlist is the caller's explicit option.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature015.py`, same rate, comparing beam+pair
  (011+013) vs +triple and vs a second pair pass (the cheap
  alternative), 3 and 4 stages. No real-tensor claim.

## Clarifications

- It does not compose new training or refit centers (012/014 remain
  orthogonal and compose beforehand); it is code refinement like 013.
- Per-subvector adaptive shortlist remains deferred: the measured gain of the
  fixed triple already beats the extra pair; adaptivity would add a
  heuristic without evidence of need.
