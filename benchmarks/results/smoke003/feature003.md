# Feature 003 benchmark results

Matrix 256x256 Gaussian/sqrt(n), seed 20261208; batch 8; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

| Representation | Artifact bytes | Bits/weight | vs FP16 size | Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 131256 | 16.022 | 1.00x | 1.09 | 1.09 | 0.0000 | 1.00000 | 0.00 |
| int4 | 34072 | 4.159 | 3.85x | 1.14 | 1.59 | 0.1004 | 0.99495 | 0.05 |
| int2 | 17688 | 2.159 | 7.42x | 0.79 | 0.85 | 0.3824 | 0.92398 | 0.04 |
| vq_dim4 | 18720 | 2.285 | 7.01x | 0.99 | 1.01 | 0.2983 | 0.95448 | 0.88 |
| additive2 | 24880 | 3.037 | 5.28x | 0.90 | 0.91 | 0.2791 | 0.96029 | 1.20 |
| additive4 | 49456 | 6.037 | 2.65x | 1.49 | 1.61 | 0.0817 | 0.99666 | 2.35 |

## Acceptance (vs same-run INT baselines)

- vq_dim4 vs int2: 2.285 vs 2.159 bits/weight; rel L2 0.2983 vs 0.3824; beats baseline error: True.
- additive2 vs int2: 3.037 vs 2.159 bits/weight; rel L2 0.2791 vs 0.3824; beats baseline error: True.
- additive4 vs int4: 6.037 vs 4.159 bits/weight; rel L2 0.0817 vs 0.1004; beats baseline error: True.
- AC-001 pass: False; AC-002 pass: False.
- vq_dim4 kernel: dense W materialized 0 bytes; max decoded slab 4096 bytes; peak incremental allocation 13256 bytes (tracemalloc).
- additive2 kernel: dense W materialized 0 bytes; max decoded slab 8192 bytes; peak incremental allocation 24992 bytes (tracemalloc).
- additive4 kernel: dense W materialized 0 bytes; max decoded slab 8192 bytes; peak incremental allocation 25056 bytes (tracemalloc).

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
