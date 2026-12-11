# Feature 004 — Converge

Implemented and measured at the full 4096×4096 size (batch 64, warmup +
7 interleaved trials with alternating order, same matrix/splits/protocol
as Feature 003; slab kernel re-measured in this run). Full artifact:
`benchmarks/results/feature004.json` / `.md`.

| Kernel | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|
| Slab (before) | 890.22 | 1000.50 | 884.44 | 0.3152 | 0.94906 |
| Lookup (after) | 227.87 | 238.62 | 224.69 | 0.3152 | 0.94906 |

- **AC-001 PASS.** Lookup output is bit-identical to the slab kernel in
  this run (max abs diff 0.0); held-out error unchanged (0.3152), as
  expected — same representation, same artifact (4,197,480 bytes, 2.002
  bits/weight, byte-identical size to Feature 003's VQ dim 4).
- **AC-002 PASS.** Median speedup 3.91× (890.22 → 227.87 ms) in the same
  interleaved run. Batch sensitivity (3 interleaved trials): batch 1
  87.46 → 29.21 ms (2.99×), batch 8 175.07 → 89.89 ms (1.95×), batch 64
  935.54 → 241.67 ms (3.87×). Lookup is faster at every batch measured,
  least so at batch 8.
- AC-003 no dense reconstruction: dense materialized 0 bytes for both;
  max lookup table 65,536 bytes (K×batch fp32), no decoded slab;
  tracemalloc peak incremental 6,396,944 bytes for lookup (includes the
  4 MiB codes transpose and the `m × batch` accumulator — the lookup
  kernel resets tracing before allocating them, a stricter accounting
  than the slab kernel's 1,115,112 bytes) vs the 33,554,432-byte dense
  FP16 tensor.
- AC-004 unit tests cover lookup vs slab and decoded reference at dim 4
  and dim 8, allocation ceiling and benchmark smoke; full suite passes.

Honest reading: on this CPU/NumPy reference, exact partial-product lookup
is a clear win for VQ dim 4 — it replaces a BLAS matmul per group
(`batch × dim @ dim × m`) with a tiny table build (`K × dim @ dim ×
batch`) plus a gather-add, and the gather is cheap relative to the saved
multiplies when `K=256 << m=4096`. The cost is memory traffic and the
codes transpose (rebuilt per call, inside the timing) and a larger
allocation peak than the slab kernel. No claim beyond this run: synthetic
Gaussian weights, warm-cache NumPy on a CPU-throttled VM, compare only
within the run. Whether the advantage holds on GPU or with real tensors
is unmeasured.

Next: additive-variant lookup (same table trick per stage) and/or a
real-tensor rate–distortion check remain the open follow-ups from
Feature 003. Per-group scales on VQ dim 4 still untested.
