# Feature 004 — Analyze

- Consistency with Feature 003 converge: lookup is evaluated on the VQ
  dim 4 kernel it named, at its size/batch/protocol; the slab kernel is
  re-measured in-run rather than compared against the recorded 905.85 ms.
- Consistency with README §2.3: lookup key is the code, table entries are
  partial products of centers with the runtime input group; acceptance
  requires end-to-end latency improvement at unchanged artifact size.
- Risk: NumPy gather cost could exceed the saved multiplies (the slab
  kernel's matmul is BLAS-backed). Prototyping measured this directly
  before implementation; the benchmark remains the verdict.
- Risk: allocation peak grows by the codes transpose plus `m × batch`
  accumulator/gather temporaries. Instrumented via tracemalloc and
  checked against the dense FP16 size in tests and benchmark.
- No spec conflicts found; format and D-15 G0 untouched.
