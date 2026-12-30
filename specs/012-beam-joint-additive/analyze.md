# Feature 012 — Analyze

- Consistency with the constitution: direct computation unchanged
  (principle 1/2 — only the encoder/training changes, kernels and representation
  are the same); measurement labeled synthetic, benchmark in a separate
  folder with configuration and caveats in the report (principle 3);
  error declared and guarded against the input and pure beam (principle 4);
  CPU reference tested before any optimization (principle 5);
  input validated with caps before allocating/encoding (principle 6);
  no new format, hence no compatibility question
  (principle 7).
- Does not duplicate merged work: 008 refits centers but reassigns
  codes one stage at a time and re-encodes greedily; 011 searches codes
  over frozen centers. The beam ↔ refit alternation is the loop
  that was missing between the two and composes with 009 (moments) without changing
  the contract. Prototype measured before the spec: starting from beam, 008
  returns the input with no gain (the guard rejects the greedy candidate),
  while beam→refit→beam improves on each pass on synthetic
  512x512 (numbers in the converge).
- Main risk: encoder cost. Each pass is a full beam
  (which already includes 011's guard greedy); `passes=2` costs up to 3
  beams. At 4096 that is expensive and was not measured (T006). The gain needs to
  be read together with the time, not in isolation.
- Reading risk: a gain on synthetic i.i.d. weights does not transfer
  automatically to a real tensor; G0 still blocks that
  question. Nothing here is proven capability on a real model.
- Alternatives considered and deferred: row lookup (behind the
  lineage decision in the inventory), quantized scales (only if a
  real tensor justifies them), full Hessian (its own spec, higher
  calibration cost), integrity/descriptor (D1–D5), beam in greedy
  residual training (out of scope in this feature).
