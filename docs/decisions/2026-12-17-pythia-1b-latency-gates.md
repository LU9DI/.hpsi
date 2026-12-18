# Pythia-1B latency: root cause + L1/L2/L3 gates (2026-12-17)

Run 50191083031 passed quality/compression/RSS gates but latency
ratio was 8.79x (135.8 s vs 15.4 s, single 256-token forward).

Root cause (profiling, local synthetic 1B shapes, batch 256,
stages 5, dim 2, group 128, 4 threads): the native kernel only
dispatched at batch == 1, so prefill never entered it; and the
build had no -fopenmp/-ffast-math, leaving the C pragmas inert.
NumPy lookup per shape: 6144x2048 4085 ms, 2048x2048 2407 ms,
2048x8192 10510 ms. The 040 tiled gather lost badly (17.4 s on
6144x2048) and stays unwired. The 041 dense-chunk kernel
(bounded slab reconstruction + SIMD FMA, OpenMP) measured
387 / 98-122 / 1014 ms (chunk 32) on those shapes.

Fix: HPSI_NATIVE_KERNEL=1 now also routes batch >= 8 to
sa_dense_chunk (chunk 8 rows, 32 rows/1 MiB slab for n > 4096,
b-major flattened OpenMP, SIMD reduction, sa_set_threads from
HPSI_NATIVE_THREADS/OMP_NUM_THREADS, default min(4, cpu)).
Batch 2..7 and default stay NumPy; any native failure falls back.
No format/rate/quality change; dense m x n never materialised.

Gates:
- L1 correctness: rel err < 1e-5 vs NumPy lookup on 1B prefill
  shapes, slab <= 1 MiB, dense_bytes_materialized == 0
  (tests/test_native_kernel_dispatch.py). PASS locally 6/6.
- L2 kernel speedup: >= 5x aggregate vs NumPy lookup on the four
  1B linear shapes at batch 256. Local aggregate ~6.7x before the
  chunk-32 widening; per-layer native linears 3.36 s local
  (shared/throttled CPU, not comparable to the CI runner).
- L3 whole-model CI: rerun pythia-1b workflow mode=all native=1
  (A/B arm native=0 reproduces the 8.79x path); quality/RSS/
  compression gates unchanged, latency_ratio target <= 2.5x.
  Stretch <= 1.10x needs a BLAS-grade/int8-VNNI kernel and is
  NOT claimed here. Publish docs/ci/pythia-1b.yml verbatim via
  web UI first (connector workflows 403).
