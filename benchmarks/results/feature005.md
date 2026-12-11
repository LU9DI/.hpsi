# Feature 005 benchmark results

Matrix 4096x4096 Gaussian/sqrt(n), seed 20261208; batch 64; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

Additive dim 8 slab (before) vs lookup (after) per variant, interleaved warmup + 7 trials, alternating order.

| Variant | Kernel | Artifact bytes | Bits/weight | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| additive2 | slab | 4203640 | 2.004 | 807.21 | 852.25 | 779.15 | 0.3277 | 0.94488 | 85.37 |
| additive2 | lookup | 4203640 | 2.004 | 270.08 | 277.65 | 265.72 | 0.3277 | 0.94488 | 85.37 |
| additive4 | slab | 8407032 | 4.009 | 895.66 | 954.01 | 878.73 | 0.1138 | 0.99356 | 93.11 |
| additive4 | lookup | 8407032 | 4.009 | 539.12 | 584.85 | 526.16 | 0.1138 | 0.99356 | 93.11 |

- additive2 speedup (median slab / median lookup): 2.99x; lookup faster: True.
- additive2 lookup vs slab max abs output diff: 7.868e-06.
- additive2 slab kernel: dense W materialized 0 bytes; max decoded slab 131072 bytes; max lookup table 0 bytes; peak incremental allocation 1180648 bytes (tracemalloc).
- additive2 lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 6409496 bytes (tracemalloc).

additive2 batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 87.72 | 26.63 | 3.29x |
| 8 | 165.11 | 91.78 | 1.80x |
| 64 | 812.75 | 261.69 | 3.11x |

- additive4 speedup (median slab / median lookup): 1.66x; lookup faster: True.
- additive4 lookup vs slab max abs output diff: 8.106e-06.
- additive4 slab kernel: dense W materialized 0 bytes; max decoded slab 131072 bytes; max lookup table 0 bytes; peak incremental allocation 1180712 bytes (tracemalloc).
- additive4 lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 10620440 bytes (tracemalloc).

additive4 batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 167.01 | 60.94 | 2.74x |
| 8 | 299.72 | 186.79 | 1.60x |
| 64 | 890.48 | 533.84 | 1.67x |

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
