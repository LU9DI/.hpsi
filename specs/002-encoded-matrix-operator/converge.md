# Feature 002 — Converge

Implemented and measured at the full 4096×4096 size (batch 64, 7 trials).
Full artifact: `benchmarks/results/feature002.json` / `.md`.

| Representation | Artifact bytes | Bits/weight | Median ms | Held-out rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|
| FP16 | 33,561,728 | 16.003 | 1207.85 | 0.0000 | 1.00000 |
| INT4 | 8,652,768 | 4.126 | 1190.18 | 0.1010 | 0.99491 |
| INT2 | 4,457,568 | 2.126 | 1183.89 | 0.3843 | 0.92326 |
| Codebook (dim 8, K=256) | 2,101,928 | 1.002 | 751.02 | 0.5703 | 0.82152 |

- AC-001 determinism: unit-tested (codebook + codes identical across runs).
- AC-002 correctness: codebook kernel matches test-only decoded reference;
  INT kernels within error bounds. 39 tests total pass (33 Feature 001 + 6).
- AC-003 no dense reconstruction: dense materialized 0 bytes, max decoded
  slab 131,072 bytes, tracemalloc peak incremental 1,180,648 bytes vs
  33,554,432-byte dense FP16 tensor.
- AC-004 benchmark artifact written with environment, seeds, splits.
- AC-005 held-out seed 303 never used for fitting/selection.

Honest reading: at 1.002 bits/weight the codebook artifact is 15.97× smaller
than FP16 and its kernel measured faster in this environment, but held-out
relative L2 error 0.5703 is far worse than INT2 (0.3843 at 2.126 bits) and
INT4 (0.1010). On synthetic Gaussian weights this representation is not
quality-competitive; no speedup/compression claim is made beyond this run.
Latency includes FP16→FP32 conversion / INT dequantization / slab decode in
NumPy on a CPU-throttled VM; compare only within the run.

Next: Feature 003 lookup experiment must beat this direct-compute baseline
end-to-end, or improve codebook quality (e.g. additive/residual codebooks)
before any model integration. No commit/push/PR made.
