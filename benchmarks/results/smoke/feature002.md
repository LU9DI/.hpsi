# Feature 002 benchmark results

Matrix 256x256 Gaussian/sqrt(n), seed 20261208; batch 8; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

| Representation | Artifact bytes | Bits/weight | vs FP16 size | Median ms | p95 ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp16 | 131256 | 16.022 | 1.00x | 0.70 | 0.70 | 0.0000 | 1.00000 | 0.00 |
| int4 | 34072 | 4.159 | 3.85x | 0.70 | 0.71 | 0.1004 | 0.99495 | 0.03 |
| int2 | 17688 | 2.159 | 7.42x | 0.70 | 0.71 | 0.3824 | 0.92398 | 0.02 |
| codebook | 12576 | 1.535 | 10.44x | 0.65 | 0.67 | 0.5405 | 0.84138 | 0.65 |

Codebook kernel: dense W materialized 0 bytes; max decoded slab 8192 bytes; peak incremental allocation 21168 bytes (tracemalloc).

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
