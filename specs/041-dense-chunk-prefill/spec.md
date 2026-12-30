# Feature 041 — dense chunked prefill (large batch)
Origin: converge 040 — tiled wins at batch 8, loses to numpy at
batch 64 (0.45–0.95x); recorded next step: "partial dense
matmul". Random gather in the table (8 MB/tile) is the bottleneck.
## Scope
- `sa_dense_chunk` in `native/scaled_additive.c`: rebuilds
  W[chunk=256][n] from the codes (transient 256*n*4 B = 1–4 MB,
  codes remain compressed), y=x@W^T vectorized (-ffast-math).
- `benchmarks/feature041.py`: real 410m artifact (033), unique
  shapes, batch 8/64, dense vs tiled (040) vs numpy, relative error.
- Batch1 decode remains native per row (036), untouched.
  No new format/rate, no cost/deps. Nothing deleted.
## AC
- AC-001 relative error vs numpy < 1e-5 (incl. chunk edges).
- AC-002 honest same-run speedup batch 8/64; if it does not beat
  numpy at batch 64, declare it and do not adopt it.
- Transient memory declared; G0 NOT approved by this feature.
