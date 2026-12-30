# Feature 014 — Analyze

- Consistency with the constitution: direct computation unchanged
  (principle 1/2 — only the encoder changes, kernels and representation are the
  same); measurement labeled synthetic, benchmark in a separate folder
  with configuration and caveats (principle 3); error declared and
  guarded against the baseline pipeline (principle 4); CPU reference
  tested before any optimization (principle 5); input
  validated with caps (`MAX_RESTARTS`) before training
  (principle 6); no new format (principle 7).
- Does not duplicate merged work: 003 trains one restart, 011/013
  search codes over frozen centers from one training, 012
  refits centers from that training. None explores the training
  initialization variance; multi-restart composes before all of them,
  including with moments (009), without changing the contract.
- Main risk: small gain, not always present. Synthetic
  512x512 prototype, 4 restarts fully evaluated: −0,47%
  MSE over the beam+pair baseline at 2 stages and 0% at 4 (the baseline
  was the best of the four). Greedy selection can still miss the
  best final among non-finalists; the guard only promises never
  worse than the baseline, not the optimum among restarts.
- Reading risk: synthetic i.i.d. weights are not a real tensor; the
  variance across restarts can be larger or smaller on real weights.
  G0 still blocks that question. Nothing here is proven
  capability on a real model.
- Alternatives considered: full final pipeline on all restarts
  (optimum among restarts, but `restarts`x beam+pair, which dominates the
  encode), greedy-only selection without a guard (can deliver worse than the
  baseline, measured in the prototype), beam-joint per restart (even
  higher cost, out of scope). Still deferred: row lookup
  (lineage), quantized scales (only if a real tensor justifies it),
  3-opt/adaptive shortlist, integrity/descriptor (D1–D5).
