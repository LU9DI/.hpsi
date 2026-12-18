# Native prefill dispatch wiring (2026-12-17)

No GO. G9: PASS_WITH_RESTRICTIONS. FINAL_GO: BLOCKED. No gate,
format, rate or quality criterion moved; latency ladder unchanged
(L1 <= 3.00x, L2 <= 1.60x, L3 <= 1.10x at PPL <= 3.50%,
whole >= 1.70x, dense = 0; no 7B while 1B > 1.60x).

## Gap (dedupe)

Pythia-1B passed quality/compression (PPL +3.39%, linears 2.04x,
whole 1.74x, RSS 2.81 GB, dense = 0) at latency 8.79x. The native
kernel was wired only for batch 1 (036 decode), so the 512-token
prefill in `benchmarks/pythia_1b_bench.py` never reached native
code. The chunked-dense prefill kernel already existed in
`native/scaled_additive.c` (`sa_dense_chunk`, Feature 041:
1.19-14.94x vs NumPy lookup at batch 64 on every Pythia-410m
shape, rel err ~1e-7) but was never dispatched. Additionally the
runtime compile used plain `-O3`, leaving the C OpenMP pragmas
inert -- the 040/041 measurements used `-fopenmp -ffast-math
-march=native`.

## Slice

Opt-in only (`HPSI_NATIVE_KERNEL=1`, default unchanged):
batch 1 -> `sa_kernel`; batch >= 8 -> `sa_dense_chunk` with a
transient decoded row chunk capped at 4 MiB and always < m rows
(never the full dense weight; recorded in
`stats.max_decoded_slab_bytes`, `dense_weight_bytes_materialized`
stays 0); batch 2..7 stays NumPy (036/040: native loses or is
unmeasured there). Compile tries
`-O3 -march=native -ffast-math -fopenmp`, then
`-O3 -ffast-math -fopenmp`, then plain `-O3`; any failure falls
back to the NumPy kernel. `-ffast-math` reassociation is the
declared numeric change (041 rel err ~1e-7; tests pin < 1e-5).

`pythia_1b_bench.py` now records `native_kernel_env` and the
forward sub-profile (`profile_s`: gelu/ln/rotary/embed/cast/attn/
raw_matmul) on both arms, so the next 1B run splits coded-kernel
time from attention/residual-QKV/other. `docs/ci/pythia-1b.yml`
gains a `native_kernel` dispatch input (publish verbatim to
`.github/workflows/` through the web UI; connector push there
returns 403) and smoke mode also runs
`benchmarks/native_prefill_latency.py --quick` (synthetic exact
1B shapes, stages 5/dim 8/group 128, batch 64/512, lookup vs
slab vs native interleaved medians).

## Evidence / next

Before: 1B latency 8.79x (NumPy lookup prefill); 041 batch-64
native-vs-lookup 1.19-14.94x. After: unit tests pin prefill
numerics/stats/limits in CI; the measured 1B A/B is the next
`pythia-1b` dispatch with `native_kernel=true` against the same
fixture hash -- no 1B latency number is claimed in this slice.
If native prefill still leaves 1B > 1.60x, the next bottleneck
is the naive C GEMM vs BLAS (blocked/tiled GEMM or slab+BLAS at
batch 512, compared head-to-head in native_prefill_latency.py)
and/or the raw fp16 QKV matmul + attention share from
`profile_s`.
