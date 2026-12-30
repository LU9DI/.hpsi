# Feature 015 — Analyze

- Constitution: direct computation unchanged (1/2 — only the encoder
  changes); measurement labeled synthetic in a separate folder (3); error
  declared and guarded against the input (4); CPU reference tested
  before optimization (5); input validated with ceilings before
  refining (6); no new format (7).
- Does not duplicate: 003 swaps one stage, 011 searches prefixes, 012
  refits centers, 013 re-optimizes pairs, 014 explores restarts.
  None re-optimizes three codes jointly; the prototype shows
  that the pair saturates and the triple still gains (−0,38% shortlist 8,
  4 stages) where the extra pair gains ≈0.
- Main risk: cubic cost in the shortlist. Mitigated by a default of
  8, an adaptive chunk, and disclosed cost; shortlist 12 gains more
  (−0,64%) at ~2,2x the time of 8 in the prototype — the caller's decision.
- Reading risk: synthetic i.i.d. weights are not a real tensor;
  G0 still blocks that question. Nothing here is proven
  capability on a real model.
- Alternatives: adaptive shortlist (heuristic without evidence,
  deferred), 4-opt (quartic cost, no prototype justifying it),
  beam-joint per restart (higher cost, out of scope). Still
  deferred: row lookup (lineage), quantized scales,
  integrity/descriptor (D1–D5).
