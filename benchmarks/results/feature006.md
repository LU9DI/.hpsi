# Feature 006 benchmark results

Matrix 4096x4096 Gaussian/sqrt(n), seed 20261208; batch 64; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

VQ dim 4 unscaled vs per-group scales (group 128, post-hoc and normalized) vs INT2, interleaved warmup + 7 trials, alternating order.

| Representation | Artifact bytes | Bits/weight | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vq_dim4 | 4197480 | 2.002 | 380.35 | 501.25 | 223.17 | 0.3152 | 0.94906 | 26.85 |
| vq_dim4_scaled128_posthoc | 4459728 | 2.127 | 343.72 | 526.32 | 230.59 | 0.3137 | 0.94955 | 27.05 |
| vq_dim4_scaled128_normalized | 4459728 | 2.127 | 366.19 | 424.70 | 233.93 | 0.3111 | 0.95041 | 17.53 |
| int2 | 4457568 | 2.126 | 1968.84 | 2214.33 | 1617.62 | 0.3843 | 0.92326 | 8.20 |

- vq_dim4_scaled128_posthoc: rel L2 0.3137 vs unscaled 0.3152 (0.46% lower) for +0.125 bits/weight; vs INT2 0.3843 at +0.001 bits/weight relative to INT2; beats INT2 error: True; latency ratio vs unscaled lookup: 0.90x.

- vq_dim4_scaled128_normalized: rel L2 0.3111 vs unscaled 0.3152 (1.30% lower) for +0.125 bits/weight; vs INT2 0.3843 at +0.001 bits/weight relative to INT2; beats INT2 error: True; latency ratio vs unscaled lookup: 0.96x.
- AC-001 pass: True; AC-003 pass (latency ratio <= 1.25x): True; post-hoc scale fit 0.21 s.
- vq_dim4 kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 6396944 bytes (tracemalloc).
- vq_dim4_scaled128_posthoc kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 7970072 bytes (tracemalloc).
- vq_dim4_scaled128_normalized kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 65536 bytes; peak incremental allocation 7970072 bytes (tracemalloc).

Post-hoc group-size sensitivity (same codes/codebook):

| Group | Artifact bytes | Bits/weight | Held-out rel L2 |
|---:|---:|---:|---:|
| 256 | 4328656 | 2.064 | 0.3145 |
| 512 | 4263120 | 2.033 | 0.3148 |

Synthetic weights only; no speedup/compression claim beyond these measured numbers. Scales' value on real tensors is unmeasured.
