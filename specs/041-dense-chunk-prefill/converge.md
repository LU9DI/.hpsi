# Converge 041
- AC-001 ok: relative error 2,3–3,5e-07 vs numpy on the real artifact;
  unit test covers chunk edges (300 rows, chunk 64),
  dim 2/4, batch 1/8/64.
- AC-002 ok at batch 64 (interleaved, contended VM, ratios):
  dense beats numpy on all 4 shapes (1,19–14,94x) and the tiled 040
  (1,80–10,70x). Batch 8: wins 3/4 (loses 3072x1024, 0,87x).
  Caveat: heavy contention inflates extreme ratios (1024x1024);
  consistent direction, magnitude to confirm on a quiet VM.
- Memory: transient W 1 MB (n=1024) to 4 MB (n=4096) per linear;
  codes remain compressed, nothing dense persisted.
- Decision: candidate for the batch>=64 prefill path (and >=8 on
  most shapes); batch1 decode remains native 036. Whole-model
  prefill on a quiet VM pending before adopting it in the runtime.
- G0 remains NOT approved (no heavy local model demonstrated).
