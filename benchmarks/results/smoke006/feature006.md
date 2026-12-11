# Feature 006 benchmark results

Matrix 256x256 Gaussian/sqrt(n), seed 20261208; batch 8; held-out seed 303; Python 3.12.3, NumPy 1.26.4, Linux-7.0.0-56-generic-x86_64-with-glibc2.39, CPUs 4.

VQ dim 4 unscaled vs per-group scales (group 128, post-hoc and normalized) vs INT2, interleaved warmup + 2 trials, alternating order.

| Representation | Artifact bytes | Bits/weight | Median ms | p95 ms | Min ms | Held-out rel L2 | Cosine | Encode s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vq_dim4 | 18720 | 2.285 | 0.99 | 1.00 | 0.99 | 0.2983 | 0.95448 | 2.02 |
| vq_dim4_scaled128_posthoc | 19848 | 2.423 | 1.00 | 1.01 | 1.00 | 0.2973 | 0.95480 | 2.07 |
| vq_dim4_scaled128_normalized | 19848 | 2.423 | 1.00 | 1.00 | 1.00 | 0.2893 | 0.95725 | 2.03 |
| int2 | 17688 | 2.159 | 0.72 | 0.73 | 0.72 | 0.3824 | 0.92398 | 0.01 |

- vq_dim4_scaled128_posthoc: rel L2 0.2973 vs unscaled 0.2983 (0.34% lower) for +0.138 bits/weight; vs INT2 0.3824 at +0.264 bits/weight relative to INT2; beats INT2 error: True; latency ratio vs unscaled lookup: 1.01x.

- vq_dim4_scaled128_normalized: rel L2 0.2893 vs unscaled 0.2983 (3.01% lower) for +0.138 bits/weight; vs INT2 0.3824 at +0.264 bits/weight relative to INT2; beats INT2 error: True; latency ratio vs unscaled lookup: 1.01x.
- AC-001 pass: True; AC-003 pass (latency ratio <= 1.25x): True; post-hoc scale fit 0.05 s.
- vq_dim4 kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 50128 bytes (tracemalloc).
- vq_dim4_scaled128_posthoc kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 65344 bytes (tracemalloc).
- vq_dim4_scaled128_normalized kernel: dense W materialized 0 bytes; max decoded slab 0 bytes; max lookup table 8192 bytes; peak incremental allocation 65344 bytes (tracemalloc).

Post-hoc group-size sensitivity (same codes/codebook):

| Group | Artifact bytes | Bits/weight | Held-out rel L2 |
|---:|---:|---:|---:|
| 256 | 19336 | 2.360 | 0.2975 |

Synthetic weights only; no speedup/compression claim beyond these measured numbers. Scales' value on real tensors is unmeasured.
