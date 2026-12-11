# Feature 003 benchmark results

Matrix 4096x4096 Gaussian/sqrt(n), seed 20261208; batch 64; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-44-generic-x86_64-with-glibc2.39, CPUs 4.

| Representation | Artifact bytes | Bits/weight | vs FP16 size | Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 33561728 | 16.003 | 1.00x | 1274.77 | 1375.44 | 0.0000 | 1.00000 | 0.07 |
| int4 | 8652768 | 4.126 | 3.88x | 1220.45 | 1236.11 | 0.1010 | 0.99491 | 4.68 |
| int2 | 4457568 | 2.126 | 7.53x | 1234.02 | 1284.44 | 0.3843 | 0.92326 | 4.71 |
| vq_dim4 | 4197480 | 2.002 | 8.00x | 905.85 | 1032.40 | 0.3152 | 0.94906 | 10.61 |
| additive2 | 4203640 | 2.004 | 7.98x | 827.34 | 871.07 | 0.3277 | 0.94488 | 42.41 |
| additive4 | 8407032 | 4.009 | 3.99x | 888.63 | 923.65 | 0.1138 | 0.99356 | 88.76 |

## Acceptance (vs same-run INT baselines)

- vq_dim4 vs int2: 2.002 vs 2.126 bits/weight; rel L2 0.3152 vs 0.3843; beats baseline error: True.
- additive2 vs int2: 2.004 vs 2.126 bits/weight; rel L2 0.3277 vs 0.3843; beats baseline error: True.
- additive4 vs int4: 4.009 vs 4.126 bits/weight; rel L2 0.1138 vs 0.1010; beats baseline error: False.
- AC-001 pass: True; AC-002 pass: False.
- vq_dim4 kernel: dense W materialized 0 bytes; max decoded slab 65536 bytes; peak incremental allocation 1115112 bytes (tracemalloc).
- additive2 kernel: dense W materialized 0 bytes; max decoded slab 131072 bytes; peak incremental allocation 1180648 bytes (tracemalloc).
- additive4 kernel: dense W materialized 0 bytes; max decoded slab 131072 bytes; peak incremental allocation 1180712 bytes (tracemalloc).

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
