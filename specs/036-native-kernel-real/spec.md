# Feature 036 — Native C kernel (batch1 decode) on the real artifact
Origin: 1.4B decode 0,29 tok/s (numpy lookup); G0 NOT approved.
Feature 034 (calibration) active in work-028-repo by a parallel
agent — this feature runs in a separate clone, without touching it.
## Scope
- C99 kernel (ctypes, -O3 -march=native, no cost/deps) for
  generic scaled-additive dim2/stages: table T[s][g][K]=x_g·centro
  + gather by code with per-group scale. Batch 1 (decode) and
  batch>1 (outer loop). Never materializes dense m×n.
- Correctness vs scaled_additive_lookup_kernel (synthetic + real
  tensors from the 033 410m artifact, outside Git) and interleaved
  median time on the real 410m shapes, batch 1/8/64.
- No push/PR/merge/release/visibility/force-push; nothing
  deleted; models outside Git; short local commit.
## AC
- AC-001 rel. error <1e-5 vs numpy on synthetic and real.
- AC-002 batch1 speedup reported honestly (shared VM);
  if <1, declare it and do not adopt.

Publication note: local work was born as Feature 035 (commit 848ec00), but main already had another merged Feature 035 (PR #34, synthetic kernel); renumbered to 036 without overwriting anything. Kernel here: real 033 410m artifact. G0 NOT approved.
