# Feature 006 — Converge

Implemented and measured at the full 4096×4096 size (batch 64, warmup +
7 interleaved trials with alternating order, same matrix/splits/protocol
as Feature 003; unscaled VQ dim 4 and INT2 re-measured in this run).
Full artifact: `benchmarks/results/feature006.json` / `.md`.

| Representation | Artifact bytes | Bits/weight | Median ms | Min ms | Held-out rel L2 | Cosine |
|---|---:|---:|---:|---:|---:|---:|
| VQ dim 4 unscaled | 4,197,480 | 2.002 | 380.35 | 223.17 | 0.3152 | 0.94906 |
| Scaled 128 post-hoc | 4,459,728 | 2.127 | 343.72 | 230.59 | 0.3137 | 0.94955 |
| Scaled 128 normalized | 4,459,728 | 2.127 | 366.19 | 233.93 | 0.3111 | 0.95041 |
| INT2 | 4,457,568 | 2.126 | 1968.84 | 1617.62 | 0.3843 | 0.92326 |

- **AC-001 PASS, with the rate verdict stated plainly.** Both scaled
  variants beat unscaled error (post-hoc 0.3152 → 0.3137, −0.46%;
  normalized → 0.3111, −1.30%) for +0.125 bits/weight (+6.25% rate).
  That is a poor rate–distortion trade on i.i.d. Gaussian weights:
  the rate buys roughly a fifth to a tenth of its proportional value
  in error reduction. Normalizing before training is worth ~3× the
  post-hoc gain at identical artifact size, so if scales are used,
  they belong in the encode loop, not bolted on after. Group-size
  sensitivity (post-hoc, same codes): group 256 → 0.3145 at 2.064
  bits/weight, group 512 → 0.3148 at 2.033 — most of the (small)
  gain is already captured at group 512 for a quarter of the scale
  bytes.
- **AC-002 reported as specified.** Scaled artifact is 4,459,728
  bytes = 2.127 bits/weight, i.e. +0.001 bits/weight (+2,160 bytes)
  above INT2's 2.126 — the same 262,144 scale bytes INT2 pays, plus
  codebook/container overhead. At that essentially-equal rate the
  scaled variants' error (0.3137 / 0.3111) remains far below INT2's
  0.3843, as unscaled VQ already was at lower rate.
- **AC-003 PASS by the stated criterion, with noisy evidence.**
  Median latency ratios vs unscaled lookup measured 0.90× (post-hoc)
  and 0.96× (normalized), under the 1.25× ceiling — but this run's
  medians are contaminated by VM throttling (unscaled median
  380.35 ms vs 227.87 ms in Feature 004; encode times likewise
  inflated). Scales do not make the kernel faster; the honest reading
  is the minima (223.17 / 230.59 / 233.93 ms), which put grouped
  accumulation within ≈5% of unscaled, consistent with the ≈1.07×
  prototype in plan.md. No latency claim beyond "no large overhead
  observed".
- AC-004 no dense reconstruction: dense materialized 0 bytes for all
  three VQ kernels; max lookup table 65,536 bytes (K×batch fp32);
  tracemalloc peak 6,396,944 bytes unscaled, 7,970,072 bytes scaled
  (extra `m × batch` group buffer + fp32 scales, disclosed) vs the
  33,554,432-byte dense FP16 tensor.
- AC-005 unit tests cover scaled kernel vs decoded reference
  (post-hoc and normalized, batch 1), fitted-scale MSE monotonicity,
  zero-group handling and validation, allocation ceiling with
  explicit component accounting, and benchmark smoke; full suite
  passes (60 tests).

Honest reading: per-group scales are now implemented, tested and
cheap at runtime, but on synthetic i.i.d. weights they do not pay for
their rate — unscaled VQ dim 4 at 2.002 bits/weight remains the
better rate–distortion point measured so far, and group-512 post-hoc
scales are the least-bad way to buy the small gain. This says nothing
about real tensors, where per-group magnitude variation is typically
much larger and scales are expected to matter more; that remains
unmeasured and must not be claimed either way. Post-hoc scale fitting
is cheap (0.21 s). No claim beyond this run: synthetic Gaussian
weights, warm-cache NumPy on a CPU-throttled VM, compare only within
the run.

Next: jointly trained additive quantization and/or a real-tensor
rate–distortion check remain the open follow-ups from Feature 003.
See `docs/ideas-inventory-2026-12-11.md` for the mined idea inventory
and evaluation. The D-15 fixture (G0) is untouched.
