# Feature 016 — Analyze

- Constitution: direct computation unchanged (1/2 — only the encoder
  changes); measurement labeled synthetic in a separate folder (3);
  error declared and guarded against the input (4); CPU reference
  tested before optimization (5); input validated with ceilings before
  refining (6); no new format (7).
- Does not duplicate: 012 alternates beam↔centers (beam codes), 013/015
  re-optimize codes with frozen centers, 014 explores restarts.
  None refits centers for pair/triple-refined codes;
  512x512/4-stage prototype: refit-only −1.79% relative over
  beam-joint+pair+triple at ~0.1 s, full round −1.85%.
- Prototyped alternatives not chosen: adaptive shortlist
  (25%@12+75%@4: −0.62% over beam+pair ≈ fixed triple12 −0.64%, with no
  time savings — the fixed selection cost dominates); 4-opt
  shortlist 4/5 (−0.04%/−0.09% over beam+pair, below triple8);
  extra beam-joint+pair+triple pass (−2.30% relative over the
  same point, ~2x the round's time — caller composition).
- Main risk: reading the gain as real capability. Synthetic i.i.d.
  weights are not a real tensor; G0 keeps blocking that
  question. Second risk: refitted centers overfit the codes of `w`
  itself — it is the declared criterion (weight MSE /
  weighted distortion), guarded and measured, with no held-out claim
  beyond what is reported in the benchmark.
- Still deferred: adaptive shortlist, 4-opt, beam-joint per
  restart, row-wise lookup (lineage), quantized scales,
  integrity/descriptor (D1–D5).
