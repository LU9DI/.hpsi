# Feature 005 — Analyze

- Consistency with Feature 004 converge: additive-variant lookup is the
  follow-up it named, evaluated at its size/batch/protocol; the slab
  kernel is re-measured in-run per variant rather than compared
  against Feature 003's recorded 827.34 / 888.63 ms.
- Consistency with README §2.3: lookup key is the per-stage code, table
  entries are partial products of stage centers with the runtime input
  group; acceptance requires end-to-end latency improvement at
  unchanged artifact size.
- Risk: gather-add cost scales with stage count while the saved slab
  matmul does not, so the 4-stage speedup may be much smaller than
  additive-2's, or negative at some batch. The benchmark measures both
  variants and batch 1/8/64; a negative result is reportable (AC-002).
- Risk: allocation peak grows by the codes transpose (stages × codes
  bytes) plus `m × batch` accumulator/gather temporaries.
  Instrumented via tracemalloc and checked against the dense FP16
  size in tests and benchmark.
- Quality is unchanged by construction (same representation); the
  benchmark re-measures held-out error to prove it, not to claim an
  improvement. Per-group scales and real-tensor checks remain open
  follow-ups, untouched here.
- No spec conflicts found; format and D-15 G0 untouched.
