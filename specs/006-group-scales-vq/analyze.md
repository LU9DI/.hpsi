# Feature 006 — Analyze

- Consistency with Feature 003/004/005 converge: per-group scales on
  VQ dim 4 is the follow-up they named, evaluated at their
  size/batch/protocol; unscaled VQ dim 4 and INT2 are re-measured
  in-run rather than compared against recorded 0.3152 / 0.3843.
- Consistency with constitution #4 (every lossy codec declares its
  error): scales are declared codec parameters, stored in the
  artifact, counted in bits/weight, and their fitting rule is part of
  the spec (FR-002), including fp16 storage rounding.
- Risk: on i.i.d. Gaussian weights the gain may be smaller than the
  rate spent is worth (prototype at 2048×2048: unscaled rel L2
  0.3121, post-hoc group-128 0.3105, normalized group-128 0.3102 —
  ≈0.5% relative gain for +6.25% rate). AC-001 therefore judges gain
  against rate, and a "scales don't pay here" verdict is reportable.
  The result must not be extrapolated to real tensors either way.
- Risk: scaled artifact may land slightly above INT2's rate (same
  262,144 scale bytes, plus codebook/container overhead the INT
  artifact doesn't carry). AC-002 requires stating the delta.
- Risk: kernel overhead if scales were applied per subvector
  (prototyped ≈1.75×); grouped accumulation (FR-004) is the
  mitigation, prototyped ≈1.07×, judged by AC-003 in the full run.
- Allocation: one extra `m × batch` fp32 group buffer vs Feature 004;
  instrumented via tracemalloc, checked against dense FP16 size.
- No spec conflicts found; format and D-15 G0 untouched. Real-tensor
  rate–distortion remains an open follow-up, untouched here.
