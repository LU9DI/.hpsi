# Feature 040 — native batch-tile kernel (prefill)
Origin: 036 converge — the per-row native kernel loses to numpy at
batch>=8 (0,19–1,12x); prefill/prompt stays on the slow numpy path.
Batch1 decode already uses native (2,3x whole-model), untouched.
## Scope
- `sa_kernel_tiled` in `native/scaled_additive.c`: 8 rows per tile,
  each code loaded 1x per tile, tile-only table (cache),
  table construction and row loop in OpenMP. Same signature.
- `benchmarks/feature040.py`: real 410m artifact (033), unique shapes,
  batch 1/8/64, tiled vs per-row native vs numpy, relative error.
- No new format/rate, no cost/deps. Research/bench, nothing deleted.
## AC
- AC-001 relative error vs numpy < 1e-5 (incl. tile edges 9/17).
- AC-002 honest same-run speedup at batch 8/64; if it does not beat
  numpy, declare it and do not adopt.
- G0 NOT approved by this feature.
