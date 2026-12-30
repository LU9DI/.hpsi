# Feature 016 — Triple↔centers alternation (triple-joint)

Origin: the gap between Features 012 and 015. Beam-joint (012)
refits centers for beam codes and re-encodes; the triple (015)
re-optimizes codes over frozen centers. No function refits
the centers for codes already refined by pair/triple — the centers
remain those from greedy/beam-joint training, even though the codes have
changed. Synthetic 512x512 prototype, 4 stages, over the best
existing pipeline (beam-joint 2 passes + pair + triple8,
MSE 1,398141e-5): refitting the centers for those codes alone falls
to 1,373046e-5 (−1,79% relative, ~0,1 s); triple→refit→triple
reaches 1,372360e-5 (−1,85%). Alternatives measured at the same point:
triple shortlist 12 gains only −0,22% relative; an extra
beam-joint+pair+triple pass gains more (−2,30% relative) at ~2x the
triple-joint round's time — a caller composition, not duplicated here.
Adaptive shortlist and 4-opt, open items from the 015 converge, were
prototyped and not chosen: adaptive 25%@12+75%@4 ≈ fixed triple12
in gain and time (−0,62% vs −0,64% over beam+pair); 4-opt
shortlist 4/5 gained −0,04%/−0,09% over beam+pair, far below
triple8 (−0,38%). No real fixture (D-15 G0 remains blocked;
no synthetic fixture replaces that gate), no format
change, no D1–D5 decision (Feature 007 untouched), and no lineage
decision: same `AdditiveRepresentation`, same stages/K/dim and
bytes; kernels do not change. Center values change (fp16, same
shape/bytes) — that is the point of the feature.

## Requirements

- FR-001: `refine_additive_triple_joint(w, rep, passes=1,
  shortlist=8, moments=None)` runs, per pass: triple
  refinement (015) over the incumbent; sequential center refit
  for the resulting codes (`_refit_additive_centers`, 012,
  weighted mean with `moments`, 009); a new triple refinement
  over the refitted centers. The intermediate refit-only candidate
  (codes from the first triple, new centers) is also
  evaluated — the prototype showed it captures almost all the
  gain.
- FR-002 (guard): a pass is accepted only if the best measured candidate
  (weight MSE, or weighted distortion with `moments`) is
  strictly smaller than the incumbent; otherwise it stops and returns the
  incumbent. The result is never worse than the input; extra passes
  never hurt. Default `passes=1`: the second measured round
  gained only −0,10% relative (saturation).
- FR-003: Rate unchanged (same codes/codebooks shapes/bytes);
  kernels 003/005 consume it without change.
- FR-004: Deterministic (no RNG). Full validation before
  refining (codec pattern): `passes >= 1`, `shortlist` in
  `1..MAX_CODEBOOK_K`, `rep` shape == `w`, `moments` valid.
  `stages < 3` returns `rep` unchanged (no triple, no
  alternation; a pure refit for 1–2 stages is out of scope).
- FR-005 (disclosed cost): encoder-only. Per pass, 2x the triple's
  cost (015) plus a refit `O(stages * m * n)` with dense fp32
  copies (008/012/013/015 discipline).
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature016.py`, same rate, ladder beam+pair →
  beam-joint+pair+triple (best existing composition) →
  +triple-joint 1 and 2 passes, and the triple12 alternative at the same
  point, 3 and 4 stages. No real-tensor claim.

## Clarifications

- It does not re-encode with beam (012 remains orthogonal and composes before or
  after; the measured extra beam-joint pass gains more at ~2x the
  time — the caller's cost decision).
- It does not train new codebooks or change K/dim/stages; it refits only the
  center values for the refined codes.
- Adaptive shortlist and 4-opt remain deferred with new evidence
  (prototypes above); beam-joint per restart remains open.
