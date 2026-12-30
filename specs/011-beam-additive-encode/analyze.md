# Feature 011 — Analyze

- Consistency with the constitution: direct computation unchanged
  (principle 1/2 — only the encoder changes, kernels and representation are the
  same); measurement labeled synthetic at test scale, with no benchmark
  number (principle 3); error declared and guarded against the
  greedy path (principle 4); CPU reference tested before
  any optimization (principle 5); input validated with caps
  before allocating (principle 6); no new format, so no
  compatibility question (principle 7).
- Does not duplicate merged work: 003 encodes greedy+refinement,
  008 refines centers+codes jointly, 009 weights the criterion.
  Beam search over prefixes is a distinct search from all three and composes with
  008/009 (joint codebooks and/or moments) without changing the contract.
- Main risk: encoder cost. Beam 8 expands 8x candidates
  per stage and the guard pays for an extra greedy encode; at 4096 that
  is expensive and was not measured (T005). The gain must be read together with the
  time in the converge, not in isolation.
- Reading risk: gain on synthetic i.i.d. weights does not transfer
  automatically to a real tensor; G0 still blocks that
  question. Nothing here is proven capability on a real model.
- Alternatives considered and deferred: row lookup (behind the
  lineage decision in the inventory), quantized scales (only if a
  real tensor justifies it), full Hessian (its own spec, higher
  calibration cost), integrity/descriptor (D1–D5).
