# Feature 030 — whole-model inference through the compressed kernel (Pythia-410m)

Origin: Feature 029 measured PPL (via dense decode of the linears) and
an isolated batch-1 kernel; D-15 G0 remains NOT approved. Decisive
bottleneck feasible at no cost: whole-model inference through the
compressed kernel, without dense decode, with tokens/s and peak RSS
vs INT4 and dense.

## Scope

- Same model/protocol as 029 (pythia-410m-deduped outside Git,
  calibration 512, linears of every layer, dim2/1 stage
  moments^0,5 vs INT4 group 128; embeddings/norms/bias/head
  intact in FP32 converted from FP16, the same in the 3 variants).
- Encode once to an artifact outside Git (codes+codebooks+
  scales; packed+scales in INT4); the inference process never
  materializes a compressed dense linear (mmap loader only copies
  non-linear tensors; the dense variant loads everything in FP32).
- Inference per variant in a separate subprocess (clean RSS):
  greedy autoregressive batch-1 decode with KV cache (16-token
  prompt from the evaluation text, 32 tokens generated, warmup
  outside the measurement) and 128-token prefill (single forward,
  PPL-128 recorded). Tokens/s, ms/token, peak RSS
  (`ru_maxrss`), accounted resident bytes.
- Correctness: logits from the kernel forward vs forward with dense
  decode of the same reps (synthetic smoke + real PPL-128
  comparable across variants); KV-cache vs full forward in the
  smoke; greedy tokens recorded per variant.
- If the batch-1 kernel is the bottleneck, optimize the lookup
  path (vectorization with bounded chunking, without materializing m×n) with
  equivalence tests, measuring before/after on the whole model.
- No cost, nothing deleted, models/artifacts outside Git, no
  push/PR/merge/release in this round. Local result.

## Requirements

- FR-001: no compressed linear is decoded dense in the
  inference process (dispatch only via kernel; dim2 kernel
  stats with `dense_weight_bytes_materialized == 0`).
- FR-002: decode and prefill tokens/s + peak RSS per variant,
  isolated subprocess, method and limits declared (CPU/numpy,
  dense FP32 head in the 3 variants — not pure FP16).
- FR-003: synthetic smoke without a real model (CI/tests) covering
  kernel-forward vs decode-forward and KV-cache vs full.
- FR-004: kernel optimization, if done, preserves numerical
  equivalence (fp32 tolerance) and the per-chunk memory bound
  recorded in stats; existing tests remain green.

## Acceptance criterion

- AC-001: real whole-model numbers recorded even if
  dim2 loses on speed; honest verdict on G0 (410M on
  CPU/numpy does not prove a heavy model; speed/RSS here are
  evidence for the path, not approval).
