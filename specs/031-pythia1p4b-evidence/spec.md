# Feature 031 — ≥1B evidence (Pythia-1.4b-deduped)

Origin: Feature 030 (410m) dim2 decode 0,97 vs INT4 0,79 tok/s,
prefill 3,8 vs 2,5, resident 569 MB equal, PPL512 3,84 vs 4,29
(029). D-15 G0 NOT approved: a ≥1B model, a larger eval, and
fast encode are missing. The decisive bottleneck feasible at no cost: repeat
PPL + kernel inference vs INT4 on a free ≥1B model.

## Scope

- EleutherAI/pythia-1.4b-deduped (Apache-2.0 via the HF API;
  1.414.647.808 params), outside Git, shard sizes + SHA-256
  recorded. The official safetensors are F32 in 2 shards
  (5,66 GB) — disk fits (132 GB free), RAM does not fit dense
  FP32 (5,66 GB + copies in a shared 7,8 GiB VM):
  everything streaming via mmap, tensor by tensor.
- Same 029/030 protocol: calibration 512, eval 512 (texts
  disjoint from 027's), linears of all layers, dim2/1 stage
  moments^0,5 sample 32768 iter 10 group 128 vs INT4 group 128.
- Streaming encode: moments via a lazy dense forward (one
  linear at a time from the mmap); encode by type, saving the artifact
  outside Git and freeing reps before the next type.
- Inference per variant in a subprocess (clean RSS): greedy
  batch-1 KV-cache decode prompt 16 / 32 tokens, prefill 128,
  PPL-512 through the kernel (without dense decoding of the linears).
  Embeddings/head resident in FP16 (converted from F32,
  head in slabs) in both variants — a declared deviation from 030
  (FP32) due to RAM; norms/bias FP32. Dense: only streaming PPL-512
  as a quality baseline (dense decode would require rereading
  4,8 GB/token from the page cache; not measured, declared).
- No cost, nothing deleted, model/artifact outside Git, no
  push/PR/merge/release. Local result.

## Requirements

- FR-001: no compressed linear decoded dense during
  inference (dim2 stats `dense_weight_bytes_materialized == 0`);
  encode never materializes the whole model.
- FR-002: PPL-512, decode/prefill tok/s, resident, peak RSS,
  encode s, bpw/artifact per variant; method and limits
  declared (CPU/numpy, shared VM, FP16 head).
- FR-003: synthetic smoke without a real model: sharded F32 store,
  streaming encode, kernel-forward vs decode-forward, KV-cache
  vs full forward.

## Acceptance criterion

- AC-001: real ≥1B numbers recorded even if dim2 loses;
  an honest verdict on G0 (1,4B on CPU/numpy still does not prove a
  heavy model; the eval remains 512 tokens and encode remains measured,
  not optimized in this round).
