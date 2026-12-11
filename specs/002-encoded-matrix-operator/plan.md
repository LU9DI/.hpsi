# Feature 002 — Plan

## Design

- `hpsi/codec.py` (NumPy, optional `bench` extra; core container stays
  stdlib-only): deterministic data generation, INT4/INT2 groupwise symmetric
  quantization + bit packing + chunked-dequant kernel, codebook k-means
  training/encoding, direct-compute codebook kernel with allocation counters.
- `benchmarks/feature002.py`: CLI that builds each representation, stores it
  in a Feature 001 container in a temp dir, reloads encoded tensors from the
  container, times kernels, computes held-out error vs FP16, and writes
  `benchmarks/results/feature002.json` + `.md`.
- `tests/test_feature002.py`: small-size correctness/determinism/allocation
  tests (skipped cleanly if NumPy is absent).

## Direct-compute kernel

For each input group `g` (8 columns): decode only the `m × 8` slab
`C[codes[:, g]]` (fp32) and accumulate `X[:, 8g:8g+8] @ slab.T` into `Y`.
No `m × n` array is allocated; counters record max slab bytes and
`dense_weight_bytes_materialized = 0` by construction, cross-checked with
tracemalloc peak during the kernel.

## Deviations

- Python/NumPy CPU reference instead of Rust (no cargo/rustc in environment,
  same deviation as Feature 001). Binary container contract unchanged;
  encoded tensors are raw tensors in the v0 container, no new codec id yet —
  a registered codec id is deferred until the representation stabilizes.
- 4096×4096 is run as specified; reduced sizes only in unit tests.

## Risks

- NumPy BLAS threading makes FP16 latency environment-specific: record
  environment, compare only within the same run.
- K-means on Gaussian weights is a weak compressor; report measured error
  without extrapolating to trained model weights.
