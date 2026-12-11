# Feature 002 benchmark results

Matrix 4096x4096 Gaussian/sqrt(n), seed 20261208; batch 64; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-44-generic-x86_64-with-glibc2.39, CPUs 4.

| Representation | Artifact bytes | Bits/weight | vs FP16 size | Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 33561728 | 16.003 | 1.00x | 1207.85 | 1227.15 | 0.0000 | 1.00000 | 0.07 |
| int4 | 8652768 | 4.126 | 3.88x | 1190.18 | 1224.94 | 0.1010 | 0.99491 | 4.82 |
| int2 | 4457568 | 2.126 | 7.53x | 1183.89 | 1232.47 | 0.3843 | 0.92326 | 4.57 |
| codebook | 2101928 | 1.002 | 15.97x | 751.02 | 790.18 | 0.5703 | 0.82152 | 8.59 |

Codebook kernel: dense W materialized 0 bytes; max decoded slab 131072 bytes; peak incremental allocation 1180648 bytes (tracemalloc).

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
