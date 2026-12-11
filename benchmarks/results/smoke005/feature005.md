# Feature 005 benchmark results

Matrix 256x256 Gaussian/sqrt(n), seed 20261208; batch 8; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

Additive dim 8 slab (before) vs lookup (after) per variant, interleaved warmup + 2 trials, alternating order.

| Variant | Kernel | Artifact bytes | Bits/weight | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| additive2 | slab | 24880 | 3.037 | 0.92 | 0.92 | 0.91 | 0.2791 | 0.96029 | 1.43 |
| additive2 | lookup | 24880 | 3.037 | 1.28 | 1.28 | 1.27 | 0.2791 | 0.96029 | 1.43 |
| additive4 | slab | 49456 | 6.037 | 1.60 | 1.82 | 1.38 | 0.0817 | 0.99666 | 2.81 |
| additive4 | lookup | 49456 | 6.037 | 2.79 | 2.82 | 2.76 | 0.0817 | 0.99666 | 2.81 |

- additive2 speedup (median slab / median lookup): 0.72x; lookup faster: False.
- additive2 lookup vs slab max abs output diff: 1.013e-06.
- additive2 slab kernel: dense W materialized 0 bytes; max decoded slab 8192 bytes; max lookup table 0 bytes; peak incremental allocation 24992 bytes (tracemalloc).
- additive2 lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 62680 bytes (tracemalloc).

additive2 batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 0.60 | 0.46 | 1.30x |
| 8 | 0.91 | 1.27 | 0.72x |
| 64 | 3.99 | 6.52 | 0.61x |

- additive4 speedup (median slab / median lookup): 0.58x; lookup faster: False.
- additive4 lookup vs slab max abs output diff: 1.431e-06.
- additive4 slab kernel: dense W materialized 0 bytes; max decoded slab 8192 bytes; max lookup table 0 bytes; peak incremental allocation 25056 bytes (tracemalloc).
- additive4 lookup kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 95704 bytes (tracemalloc).

additive4 batch sensitivity (median ms, 3 interleaved trials):

| Batch | Slab | Lookup | Speedup |
|---:|---:|---:|---:|
| 1 | 1.08 | 0.88 | 1.23x |
| 8 | 1.41 | 2.61 | 0.54x |
| 64 | 3.89 | 13.59 | 0.29x |

Synthetic weights only; no speedup/compression claim beyond these measured numbers.
