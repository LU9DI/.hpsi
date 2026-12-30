# Feature 032 — converge

Fast encode without losing PPL, measured on Pythia-410m-deduped
(model/artifacts outside Git: `pythia-410m-artifacts-032/`),
protocol unchanged (disjoint cal/eval 512, dim2/1 stage
moments^0,5 sample 32768 iter 10 group 128; 1 stage ⇒ no
refinement). Shared VM, loadavg ~1,5–2 (peak 12,6 at the
start); same-round ratios are the signal.

## Profile (layer 12, real moments; s per linear)

Labels were the bottleneck: old "skinny" matmul 0,80–3,90 s vs
k-means++/Lloyd training 0,54–0,68 s, normalize ≤0,008 s, scale
fit 0,01–0,09 s. The reference BLAS runs the (N,2)×(2,256) matmuls
and the dense ones at 1–2,5 GFLOPS on this VM.

## Optimizations (encoder-side; same representation/rate/format)

- `_weighted_labels_fast`: dim=2 spatial shortlist (96×96 grid
  over the weight-ratio-scaled plane, buckets by log2 of the ratio,
  top-12 candidates) + exact rescoring with the true weights.
  Declared approximation: agreement with exact
  ≥0,999999 on layer 12's 4 shapes, weighted distortion
  identical at printed precision; exact fallbacks (dim≠2, K<32,
  small N, zero weight). Labels: 3,6–4,2× vs the old matmul in the
  same round (e.g.: 3,90→0,94 s).
- Exact dim=2 labels via broadcasting with a reused buffer
  (1,2–1,4× vs matmul); no matrix-sized weight tiles;
  group normalize in fp32 (declared ~1e-6 rounding change).
- Moments: forward with pre-transposed linears and no LM head
  (logits were never needed): cal128 57,9→47,1 s in the same
  round (1,23×), identical moments (max rel. diff 0,0);
  fast cal512 = 182,1 s. Moments become the largest
  remaining cost (59% of the moments+encode pipeline).

## 410m result

| Metric | Before | Now |
|---|---:|---:|
| dim2 encode (w/ decode+MSE) | 332,1 s (030) | 124,2 s (2,67×) |
| Kernel PPL-512 | 3,842 (029; INT4 4,285) | 3,847 (+0,005) |
| Kernel PPL-128 | 28,021 (030) | 28,057 |
| bpw / artifact | 4,128 / 155,8 MB | 4,128 / 155,8 MB |
| Weight MSE | 1,016e-5 (029) | 1,016e-5 |

Kernel: `dense_weight_bytes_materialized == 0`. Dim2 encode
(124 s) approaches the historical INT4 (97,0 s, 030, not remeasured)
while keeping the PPL advantage. Declared extrapolation to 1,4b
(031): encode 874 s → ~330 s by the same ratio; moments
789 s → ~640 s; not measured on the 1,4b this round.

## Declared sampling — negative

cal256 (half the calibration tokens): moments 91,4 s,
but PPL-512 4,233 vs 3,847 — calibration reduction fails;
cal512 kept. K-means sample/iter also not reduced:
16384/6 cost +2,4% weighted distortion on a real linear
(declared synthetic moments) for a small gain after the
shortlist. `feature032-cal256.json` records the round.

## Verdict

- AC-001: met (encode ≥2×, PPL within +0,02).
- D-15 G0: still NOT approved. Encode is no longer the dominant
  bottleneck on the 410m, but moments (dense calibration forward
  on CPU/numpy) dominate now; eval remains 512 tokens of one
  text and nothing outside CPU/numpy was proven. Next
  bottlenecks: cheaper moments without losing PPL (e.g.: a measured
  quantized/streaming calibration forward, not sampling),
  larger eval, and confirming fast encode on the 1,4b.
- Suite: 308 tests, 307 green; 1 pre-existing failure
  (`test_adaptive_pair.Feature018BenchmarkSmokeTests`, the same as in
  031). 032's new tests (8) green.
- No push/PR/merge/release; local commit. Nothing deleted, no
  cost, model/artifact outside Git.
