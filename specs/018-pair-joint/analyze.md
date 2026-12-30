# Feature 018 — Analyze

- Constitution: direct computation unchanged (1/2 — only the encoder
  changes); labeled synthetic measurement in a separate folder (3); declared
  error guarded against the input (4); CPU reference tested
  before optimization (5); input validated with ceilings before
  refining (6); no new format (7).
- Does not duplicate: 008 refits but re-encodes greedily (the guard
  returns the input from beam+pair at 2 stages, measured);
  012 alternates beam↔centers (beam codes); 013 re-optimizes codes
  with frozen centers; 016 alternates triple↔centers only with ≥3
  stages. None refits centers for pair-refined codes
  at 1–2 stages; 512x512/2-stage prototype: refit-only
  −0,72% and full round −0,89% relative over beam-joint+pair.
- Alternatives at the same point: joint 008 (input unchanged at 2
  stages; at 1 stage it ties the round, −1,58% over beam+pair at
  512x512 — recorded in the benchmark as a variant); extra
  beam-joint+pair pass (caller composition, not duplicated).
- Main risk: reading the gain as real capability. Synthetic
  i.i.d. weights are not a real tensor; G0 keeps blocking that
  question. Second risk: refitted centers overfit the codes of
  `w` itself — that is the declared criterion (weight MSE /
  weighted distortion), guarded and measured, with no held-out claim beyond
  what the benchmark reports. At 1 stage the gain over beam-joint
  is small (−0,29% prototype); the main value is at 2 stages.
- Still deferred: adaptive shortlist beyond the merged 017,
  4-opt, beam-joint per restart, row-wise lookup (lineage),
  quantized scales, integrity/descriptor (D1–D5).
