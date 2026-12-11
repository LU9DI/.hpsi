# Feature 003 — Converge

Implemented and measured at the full 4096×4096 size (batch 64, 7 trials,
same matrix/splits/protocol as Feature 002; INT baselines re-measured in
this run). Full artifact: `benchmarks/results/feature003.json` / `.md`.

| Representation | Artifact bytes | Bits/weight | Median ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 33,561,728 | 16.003 | 1274.77 | 0.0000 | 1.00000 | 0.07 |
| INT4 | 8,652,768 | 4.126 | 1220.45 | 0.1010 | 0.99491 | 4.68 |
| INT2 | 4,457,568 | 2.126 | 1234.02 | 0.3843 | 0.92326 | 4.71 |
| VQ dim 4 | 4,197,480 | 2.002 | 905.85 | 0.3152 | 0.94906 | 10.61 |
| Additive 2-stage dim 8 | 4,203,640 | 2.004 | 827.34 | 0.3277 | 0.94488 | 42.41 |
| Additive 4-stage dim 8 | 8,407,032 | 4.009 | 888.63 | 0.1138 | 0.99356 | 88.76 |

- **AC-001 PASS.** At 2.002–2.004 effective bits/weight (below INT2's
  2.126), both VQ dim 4 (0.3152) and additive-2 (0.3277) beat the same-run
  INT2 held-out relative L2 (0.3843) — 18% and 15% lower error at slightly
  lower rate. The Feature 002 codebook result was a rate artifact, not a
  codec verdict.
- **AC-002 NOT met.** Additive-4 at 4.009 bits/weight reaches 0.1138 vs
  INT4's 0.1010 at 4.126 bits/weight: close (13% higher error) but it does
  not beat INT4. Reported as measured; the benchmark's `ac002_pass` is
  `false`.
- AC-003 no dense reconstruction: dense materialized 0 bytes for all three
  variants; max decoded slab 65,536 bytes (VQ dim 4) / 131,072 bytes
  (additive); tracemalloc peak incremental ≈1.12–1.18 MB vs the
  33,554,432-byte dense FP16 tensor.
- AC-004 determinism, kernel-vs-decoded-reference and refinement
  monotonicity unit-tested. 46 tests total pass (33 Feature 001 + 6
  Feature 002 + 7 Feature 003).
- AC-005 benchmark artifact written with environment, seeds, splits and
  acceptance verdict. AC-006 existing tests keep passing.

Honest reading: at ≈2 bits/weight the codebook family is quality-competitive
on synthetic Gaussian weights — VQ dim 4 is the best variant measured
(lowest error, cheapest encode of the three) — and its kernel measured
faster than the INT baselines in this environment. At ≈4 bits/weight,
greedy residual additive VQ does not beat groupwise INT4; scalar
quantization with per-group scales is strong at that rate on i.i.d. data.
Additive encode is expensive (42–89 s, dominated by per-stage k-means and
refinement) and buys nothing over VQ dim 4 at 2 bits here. No
speedup/compression claim beyond this run; latency is warm-cache NumPy on a
CPU-throttled VM, compare only within the run. Synthetic weights only — a
small real tensor is still the honest next quality test.

Next: lookup acceleration is now worth evaluating on the VQ dim 4 kernel
(the quality-competitive variant), and/or a real-tensor rate–distortion
check. Per-group scales on VQ dim 4 and jointly trained additive
quantization remain untested follow-ups. No commit/push/PR made.
