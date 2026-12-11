# Feature 004 benchmark results

Matrix 256x256 Gaussian/sqrt(n), seed 20261208; batch 8; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

VQ dim 4 artifact 18720 bytes (2.285 bits/weight), encode 0.81 s. Slab (before) vs lookup (after), interleaved warmup + 2 trials, alternating order.

| Kernel | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|
| slab | 1.01 | 1.03 | 0.99 | 0.2983 | 0.95448 |
| lookup | 0.99 | 0.99 | 0.99 | 0.2983 | 0.95448 |

- Speedup (median slab / median lookup): 1.02x; lookup faster: True.
- Lookup vs slab max abs output diff: 0.000e+00.
- slab kernel: dense W materialized 0 bytes; max decoded slab 4096 bytes; max lookup table 0 bytes; peak incremental allocation 13224 bytes (tracemalloc).
- lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 50128 bytes (tracemalloc).

Batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 0.62 | 0.42 | 1.47x |
| 8 | 0.97 | 0.97 | 1.00x |
| 64 | 3.81 | 4.22 | 0.90x |

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
