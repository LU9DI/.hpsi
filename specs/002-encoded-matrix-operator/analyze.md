# Feature 002 — Analyze

Consistency check before implementation:

- Constitution #1/#2 vs FR-006: kernel is group-slab direct compute; INT
  baselines dequantize chunks but are explicitly not the HPSI path.
- Constitution #3 vs FR-007/008/009: sizes from real container files,
  latency/error measured in-run, environment recorded.
- Constitution #4: codec parameters (group 128, symmetric, saturation;
  subvector 8, K=256, fp16 codebook, fp32 accumulation) declared in spec.
- Feature 001 contract: no format change; encoded tensors stored raw.
  Registering a codec id now would freeze an experimental representation —
  deferred, noted in plan.
- Gap accepted: allocation proof is tracemalloc (Python-level) + explicit
  counters; BLAS internal buffers are not fully visible. Peak is compared
  against dense FP16 size with a wide margin, and slab size is exact.
- Gap accepted: synthetic Gaussian weights; results do not transfer to
  real-model quality. Stated in spec clarifications and results file.
