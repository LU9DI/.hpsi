# Feature 013 — Analyze

- Consistency with the constitution: direct computation unchanged
  (principle 1/2 — only the encoder changes; kernels and representation are the
  same); measurement labeled synthetic, benchmark in a separate folder
  with configuration and caveats (principle 3); error declared and
  guarded against the input (principle 4); CPU reference tested
  before any optimization (principle 5); input validated with
  ceilings before allocating/refining (principle 6); no new format
  (principle 7).
- Does not duplicate merged work: 003 swaps one code at a time, 011
  searches prefixes over frozen centers, 012 refits centers for
  beam codes. 2-opt is the strongest local optimum over codes
  with fixed centers and composes after any of them, including
  with moments (009), without changing the contract.
- Main risk: small gain. Prototype on synthetic 512x512:
  -0,72% MSE over beam (4 stages, shortlist 16) and -0,48%
  over beam-joint, for ~5 s extra on this VM — cheap next to the
  ~44 s of the beam-joint pipeline, but not an order-of-magnitude gain
  and it may saturate with a larger shortlist (measured diminishing returns).
- Reading risk: synthetic i.i.d. weights are not a real tensor; the
  gain may grow or vanish on real weights. G0 still blocks
  that question. Nothing here is proven capability on a real model.
- Alternatives measured and deferred in this round: beam in greedy
  residual training (worse at 512/4 stages), training multi-restart
  (small gain at 4x the training), exact pair without shortlist
  (K² per subvector, expensive in this reference; available via
  `shortlist >= K` with a limited chunk, with no claim of acceptable cost).
  Still deferred: row lookup (lineage), quantized scales
  (only if a real tensor justifies it), full Hessian, integrity/
  descriptor (D1–D5).
