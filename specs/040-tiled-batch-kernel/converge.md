# Converge 040
- AC-001 ok: relative error 1,2–1,6e-07 vs numpy on the real artifact;
  unit test covers tile edges (batch 1/3/8/9/17, dim 2/4).
- AC-002 mixed (interleaved, contended VM, ratios): batch 8 tiled
  beats numpy on all 4 shapes (1,10–2,53x) and the native per-row kernel on
  2/4 (1,73–2,33x); batch 64 loses to numpy (0,45–0,95x) — numpy
  amortizes the vectorized table/gather, chunking at 8 does not add up.
  TILE=16 tested on 2 shapes: no clear gain, reverted to 8.
- Decision: NOT adopted as the general prefill path; it remains a candidate
  kernel only for chunk≈8, pending whole-model prefill on a quiet VM.
  Batch1 decode remains native per-row (036).
- Open: large-batch prefill remains the bottleneck (numpy); the next honest
  step is whole-model chunked-8 prefill vs numpy, or a table via
  partial dense matmul. G0 remains NOT approved.
