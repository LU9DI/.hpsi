# Qwen gate/up fusion — pre-registered gate and synthetic evidence

Date: 2026-12-17 (recorded 2026-12-18 UTC). Slice after the Qwen2.5-7B
adapter (#167). No weights downloaded (`downloaded_bytes=0`), no
real-model quality/latency claim, G9 PASS_WITH_RESTRICTIONS and
FINAL_GO BLOCKED unchanged, root license still the owner's decision.

## Problem

`hpsi.qwen_adapter.swiglu` materializes two full `[seq, intermediate]`
activations (gate, up) plus their product. At Qwen2.5-7B geometry
(intermediate=18944) each float32 buffer is `seq * 18944 * 4` bytes.

## Slice

`hpsi/qwen_gateup.py`: block-fused SwiGLU over the intermediate
dimension — per block, `silu(x@gate[block].T) * (x@up[block].T)`
accumulates straight into the down projection. Weight slices are
views: no concatenated gate+up matrix, dense weight bytes
materialized = 0. Named activation buffers bounded by
`2 * seq * block_size * 4` bytes. Stable in-place sigmoid.
`forward_layer_fused` is the opt-in Qwen layer path; the default
`forward_layer` is unchanged.

Safe fallback: non-float32 inputs run the unfused reference formula
with `fallback_used=True` disclosed in stats (never a silent dense
cast-copy). Shape, non-finite and block-size errors fail closed.

## Pre-declared objective gate

- `max_abs_err <= 1e-5` vs the unfused reference (synthetic shape below)
- named intermediate reduction `>= 4x` (full / peak)
- `dense_weight_bytes_materialized == 0`, no fallback on the fused path
- regression tests green in CI (`tests/test_qwen_gateup.py`)

## Measured synthetic evidence

Manifest: `benchmarks/results/qwen_gateup_fusion_20261217.json`
(regenerate: `python3 benchmarks/qwen_gateup_fusion.py <out.json>`;
seed 20261217, seq=8, hidden=64, intermediate=256, block_size=32,
NumPy 1.26.4 local run of the new module in isolation).

- verdict: **PASSOU**
- max_abs_err: 1.2665987014770508e-07 (limit 1e-5)
- max_rel_err_vs_ref_peak: 4.715289698523238e-07
- peak named intermediate: 2048 B vs full 16384 B = 8.0x reduction
- blocks: 8; dense_weight_bytes_materialized: 0; fallback_used: false
- sha256 x: `1ad0798f30c553b91e30896d202e8dd36c6868791f049881cc212ba44991b83b`
- sha256 gate: `74bbd63ea2edf586d0e13126e47e6721e7572de07e3995100bb92e79a1118d5a`
- sha256 up: `41f14606051e866a9080933c6fe1cddbfcfda3266bb96d8295e649332390344c`
- sha256 down: `1f7474826560fc90e8b3a7ff9578e19397eb9b139c5c7f7e5ad935ba756fb6c8`
- sha256 fused_out: `6a522d0e8b5eb882388400480412a9a05c672d139cba40c8f33c94c53b73a098`
- sha256 reference_out: `063b2696f8c5f1d8f3beb31c2b349e1d6d2990ce22505d79969e35d33833837c`

Hashes are provenance for the recorded run (BLAS summation order may
vary by environment); the gate thresholds are the contract re-checked
by tests anywhere. Accumulation order differs from the reference, so
equivalence is numerical, not bitwise — fused/reference hashes differ
by design.

## Next bottleneck

Real-geometry (18944) block-size/latency measurement and wiring the
fused MLP into a streamed multi-layer forward; real 7B run stays
cloud/CI-only and separately gated, never the owner's PC.
