# Feature 004 benchmark results

Matrix 4096x4096 Gaussian/sqrt(n), seed 20261208; batch 64; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

VQ dim 4 artifact 4197480 bytes (2.002 bits/weight), encode 9.52 s. Slab (before) vs lookup (after), interleaved warmup + 7 trials, alternating order.

| Kernel | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|
| slab | 890.22 | 1000.50 | 884.44 | 0.3152 | 0.94906 |
| lookup | 227.87 | 238.62 | 224.69 | 0.3152 | 0.94906 |

- Speedup (median slab / median lookup): 3.91x; lookup faster: True.
- Lookup vs slab max abs output diff: 0.000e+00.
- slab kernel: dense W materialized 0 bytes; max decoded slab 65536 bytes; max lookup table 0 bytes; peak incremental allocation 1115112 bytes (tracemalloc).
- lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 6396944 bytes (tracemalloc).

Batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 87.46 | 29.21 | 2.99x |
| 8 | 175.07 | 89.89 | 1.95x |
| 64 | 935.54 | 241.67 | 3.87x |

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
