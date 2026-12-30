# HPSI — three speed layers: summary outside, computation inside, speculation and sketch in the KV

Date: 2026-12-19. Lucas's decision: keep all of these ideas on GitHub.
Status: design and gates recorded. Nothing here is a claim of measured speed
on a real model; the numbers cited are measurements already made or theoretical
ceilings stated as hypotheses. Golden rule: close the 14B PPL
(≤ +5% in each window and in aggregate, compression ≥ 3,50×) before freezing the
kernel layout, so as not to optimize a block format that is still changing.

## Original core idea

- Formula/computation inside the block: the compressed payload generates the values
  by computation, without reconstructing a dense tensor (`dense_bytes_materialized = 0`).
- Summary outside the block: a small sketch per block lets you score only the
  summaries, open a few candidates, and rerank exactly. Measured on the 14B:
  precision@10 1,000, overhead ~0,009–0,010%, blocks opened 0,21%.
- Real acceleration requires a kernel that computes directly from the compressed form.
  Measuring generation after decompressing (a tie at ~7,5 tok/s on the Kaggle T4)
  does not prove speed; it only proves that quality survives.

## Layer 1 — direct kernel (cuts the bandwidth bottleneck)

Decoding 1 token is limited by memory bandwidth, not by FLOPs.
Marlin/LUT-GEMM-style design:

- Read the compressed block once, unpack it into registers/shared
  memory, apply scale/zero, and feed the MMA without materializing FP16.
- One-time offline repack at load: permute weights and scales into the order
  of the tensor-core fragments; interleave gate/up; concatenate QKV and
  gate+up into one GEMM per layer.
- Dispatch by regime: GEMV with vectorized loads and split-K for minimal batch;
  Marlin-style tile for intermediate batch; grouped GEMM for
  prefill. A single kernel does not serve both regimes.
- Fusions: RMSNorm + activation quantization, SiLU×mul, residual and bias
  inside the kernel; CUDA Graphs against launch overhead.
- Cheap dequantization: INT4→FP16 conversion by bit trick
  (LOP3/magic number), scales pre-transposed in registers,
  symmetric when PPL allows (eliminates reading/subtracting the zero).
- Attack the rest: lm_head/embeddings and quantized KV-cache
  (FP8/INT8 + FlashDecoding) so long context does not become the bottleneck.
- Physical layout in two streams (SoA): metadata (scales, zeros,
  flags, superblock→block hierarchy) separate from the INT4 payload,
  aligned to 16/32/64 B, with prefetch of the next block. Do not interleave
  header+payload breaking alignment.
- Factored computation: Σ w_i·x_i = (d·s_j)·Σ q_i·x_i − (d_min·m_j)·Σ x_i,
  with Σx_i and dynamic activation quantization computed once per
  vector and reused by every row. Integer INT8×INT4 dot in
  registers; a register LUT decodes 32 weights in ~1 cycle.
- Candidate formats at the same bit budget (~4,50 bpw = 3,556×):
  Q4_K-style hierarchy (superblock 256, sub-blocks 32, 6-bit scales);
  16-level IQ4-style codebook (4,25 bpw, frees 0,25 bpw for mixed
  precision); g64 + ~6,25% hot INT8 channels. Evaluate one at a time,
  same windows, without loosening the gate.

### T4 hardware warning

The T4 is Turing (sm_75): it has no `cp.async` (Ampere+) that the original
Marlin uses. Manual software pipelining: interleave `ld.global` into
registers with the computation to hide DRAM latency. In long context,
fuse RoPE + attention directly into the quantized KV-cache.

Honest numbers: theoretical ceiling ~3,4–3,76× at small batch;
85–90% effective bandwidth and 20–26 tok/s are an optimistic ceiling for sm_75.
First honest milestone: ≥ 1,5× real tok/s against a fair baseline on the
T4 itself (clean cuBLAS FP16, not slow eager), 60–75% effective
bandwidth (~14–20 tok/s), counting attention, norms and lm_head in the time.

## Layer 2 — exact speculation (breaks through the bandwidth ceiling)

Even the best kernel hits the bandwidth wall. To break through it:

- Lightweight speculative decoding: n-gram/prefix lookup, Eagle or a
  DFlash-style drafter; or self-speculation (fast draft skipping
  cold blocks). Reading the compressed weights once and verifying 4–8
  tokens in parallel multiplies effective tok/s without touching the bits.
- Exact verification: does not degrade quality by construction. In
  code/agents the acceptance rate tends to be high — measure it on a real
  task, do not assume it.
- Skip blocks at runtime using the sketch itself: discarding blocks of
  low contribution in the activation before reading the payload reduces bytes
  read from VRAM and breaks through the dense limit, as long as it passes the PPL gate.

## Layer 3 — sketch in the context and KV-cache

Reuse the summary outside the block beyond the weights: select only the
relevant blocks from the history/KV, saving tokens and prefill
time. Aggressive bet: a single cycle in the container — an aligned stream
of sketch + payload where the sketch guides the fast draft and KV
pruning, and the direct kernel verifies in parallel with the full weights.

### Measured Sketch32 — strong signal with a clear limit

- Narrow regime (200 thousand blocks): sketch32 int8 recall@10 0,995,
  8,2× faster than exact search, half the bytes of sketch64
  (32 vs 64/block). Sketch64: recall 1,000, 3,9×. Two levels:
  44,9× but recall 0,14 — rejected, do not adopt.
- Long tail (200 thousand blocks, 1.000 Zipf centroids): recall@10 with
  2.000 candidates — rare cluster 0,9995; between clusters 0,833;
  frequent head 0,674; outlier_dim 0,633; heavy noise 0,622;
  weak signal 0,272. Not even 5.000 candidates saves it (max. 0,904 outside the
  rare tail). Cause: a dense cluster has thousands of near-ties and
  sketch32 does not distinguish the top-10.
- The included cost of false positives is not the bottleneck: total
  scan+gather/rerank time 16,4–19,3× faster than exact in batch;
  the sketch scan dominates the bytes, not the false positives.
- Conclusion: the architecture only closes if it is adaptive — sketch dimension and
  candidate count guided by the score gap, with fallback to a
  larger/exact sketch when the margin is small. Fixed Sketch32, no.
  At small N, exact search still wins; the summary wins at scale.

## Time accounting — condition for 1h to become ~10 min

If the three layers work together: direct kernel (~2,5×) ×
exact speculation (~2×) ≈ 5× in inference (1h → ~12 min), and the sketch
pruning KV/context pushes it below 10 min. Clear condition: most
of the hour has to be inference. If half of it is build, network,
CI or tools, not even an infinite GPU brings it below 30 min. Measure where the
time actually goes before locking in a target.

## Separate gates, in this order

1. 14B PPL ≤ +5% (each window and aggregate), compression ≥ 3,50×.
   Status on 2026-12-19: 7B approved (3,878×, +1,04% aggregate);
   14B has not passed yet — best result GPTQ intra-block32
   +9,26% aggregate, worst window +18,13%, compression 3,5523×;
   had32 alone did not help (+13,66%); INT3 dead (+19,67%).
   Next recorded lever: multi-domain calibration + act-order;
   then MagR, Qronos, protect sensitive layers, mixed precision.
   Muse Glimmer 30B only after the 14B passes and with Lucas's decision.
2. Direct kernel on the T4 ≥ 1,5× real tok/s, 60–75% of effective bandwidth,
   identical PPL (the kernel does not change the math; delta = layout bug).
3. Exact speculation: identical PPL, acceptance rate measured on a
   real task.
4. Sketch in the KV/context: tokens cut vs quality in long
   context, with an adaptive design based on score gap.

## What to kill / not do

- Layout with metadata inside the block breaking alignment.
- Any `dense_bytes_materialized > 0` on the inference path.
- Freezing the kernel layout before PPL closes.
- Fixed Sketch32 without fallback; two levels with recall 0,14.
- A speed claim from a post-decompression measurement or from a
  slow eager baseline; a theoretical ceiling presented as a result.
- Optimizing prefill/full T-MAC before decode passes the gate.

## Origin of the ideas

Lucas's design (formula inside the block, summary outside, stacking the
three layers, separate gates), local sketch32/long-tail measurements,
and research consulted with Gemini and GPT on 2026-12-19 (Marlin, Machete,
LUT-GEMM, T-MAC, llama.cpp Q4_K/IQ4, QuaRot, DuQuant, SpinQuant,
DartQuant, MagR, Qronos, AWQ, OWQ, MixLLM, n-gram/Eagle/
DFlash speculation). External ideas are hypotheses to validate in code and measurement,
not results.
