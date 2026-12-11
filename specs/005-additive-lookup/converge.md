# Feature 005 — Converge

Implemented and measured at the full 4096×4096 size (batch 64, warmup +
7 interleaved trials with alternating order per variant, same
matrix/splits/protocol as Feature 003; slab kernel re-measured in this
run). Full artifact: `benchmarks/results/feature005.json` / `.md`.

| Variant | Kernel | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine |
|---|---|---:|---:|---:|---:|---:|
| additive2 | Slab (before) | 807.21 | 852.25 | 779.15 | 0.3277 | 0.94488 |
| additive2 | Lookup (after) | 270.08 | 277.65 | 265.72 | 0.3277 | 0.94488 |
| additive4 | Slab (before) | 895.66 | 954.01 | 878.73 | 0.1138 | 0.99356 |
| additive4 | Lookup (after) | 539.12 | 584.85 | 526.16 | 0.1138 | 0.99356 |

- **AC-001 PASS.** Lookup output matches slab output at fp32 rounding
  scale in this run (max abs diff 7.868e-06 additive2, 8.106e-06
  additive4); held-out error unchanged (0.3277 / 0.1138, identical to
  Feature 003), as expected — same representations, same artifacts
  (4,203,640 bytes at 2.004 bits/weight; 8,407,032 bytes at 4.009
  bits/weight, byte-identical sizes to Feature 003).
- **AC-002 PASS.** Median speedup 2.99× for additive2 (807.21 →
  270.08 ms) and 1.66× for additive4 (895.66 → 539.12 ms) in the same
  interleaved run. Batch sensitivity (3 interleaved trials):
  additive2 batch 1 87.72 → 26.63 ms (3.29×), batch 8 165.11 → 91.78 ms
  (1.80×), batch 64 812.75 → 261.69 ms (3.11×); additive4 batch 1
  167.01 → 60.94 ms (2.74×), batch 8 299.72 → 186.79 ms (1.60×),
  batch 64 890.48 → 533.84 ms (1.67×). Lookup is faster at every
  variant/batch measured, least so at batch 8, as in Feature 004.
- AC-003 no dense reconstruction: dense materialized 0 bytes for both
  kernels and variants; max lookup table 65,536 bytes (K×batch fp32),
  no decoded slab; tracemalloc peak incremental 6,409,496 bytes
  (additive2) and 10,620,440 bytes (additive4) for lookup — includes
  the codes transpose (4 MiB / 8 MiB) and the `m × batch` accumulator,
  a stricter accounting than the slab kernel's ≈1.18 MB — vs the
  33,554,432-byte dense FP16 tensor.
- AC-004 unit tests cover lookup vs slab and decoded reference at 2
  and 4 stages (including batch 1), allocation ceiling and benchmark
  smoke; full suite passes (54 tests).

Honest reading: the stage-count scaling predicted in the spec is what
the numbers show. Additive2 lookup (270.08 ms) costs about the same
gather work as VQ dim 4 lookup in Feature 004 (227.87 ms) — same total
codes per weight — and speeds its slab kernel up 2.99×. Additive4
doubles the gather-adds while the saved slab matmul stays the same, so
its speedup drops to 1.66× and its allocation peak grows with the
8 MiB codes transpose. Lookup is still the faster kernel for every
codebook representation measured so far, but at 4 stages the margin is
thinner and the memory cost is real. Encode remains expensive
(85.37 s additive2, 93.11 s additive4 in this run) and unchanged.
No claim beyond this run: synthetic Gaussian weights, warm-cache NumPy
on a CPU-throttled VM, compare only within the run. Whether the
advantage holds on GPU or with real tensors is unmeasured, and quality
is unchanged by construction — additive4 still does not beat INT4
(Feature 003 AC-002 remains not met).

Next: per-group scales on VQ dim 4 and/or a real-tensor
rate–distortion check remain the open follow-ups from Feature 003/004.
The D-15 fixture (G0) is untouched.
