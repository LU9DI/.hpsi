# Converge 033 — einsum/streaming moments + eval 2048

## Result
- cal512 moments without sampling (cal256 remains failed):
  full forward with `np.einsum(optimize=False)` matmuls and
  weights streaming per linear (mmap/shard, no head).
  410m: 67,3 s vs historical 032 182,1 s (2,71x); same-run A/B
  cal128: 35,3 s (032) vs 14,4 s (einsum), max rel. diff
  1,04e-04 (fp32 reduction order only). 1.4b: 388,0 s vs
  historical 031 788,6 s (2,03x).
- Declared negative: quantized forward in pure numpy is
  infeasible here — micro 128x1024x4096: fp32 einsum 10,97
  GFLOPS, fp32 matmul (reference BLAS) 3,52, fp16 0,26,
  int8 0,34. Without quantized BLAS, a smaller dtype does not help.
- dim2 410m re-encode with einsum moments: 107,3 s, bpw
  4,128, MSE 1,016e-05, old-eval PPL512 3,833 vs 3,847
  (032) — no regression (AC-001 ok). Moments+encode pipeline
  410m: ~175 s vs ~306 s (032).
- New eval 2048 (declared authored text, no repetition,
  disjoint from CAL/EVAL; sha256 in feature033.json), chunked
  KV, 410m: dense FP32 PPL 35,02; dim2 55,91; INT4 66,37.
  dim2 beats INT4 by 15,8% PPL (NLL -0,171), but sits
  +60% above dense — the old repeated eval (3,83)
  hid that gap. Prefix-512 same order.
- Eval2048 1.4b NOT run in this round (declared): the 410m pair
  took ~47 min wall time on the shared VM; 1.4b moments
  measured, eval resumable from the partial
  (`--run` without `--skip-eval14`).

## Honest limits
- A single authored eval text; absolute PPL is not
  comparable to public benchmarks. Eval times are wall
  times under contention (pairs in parallel + shared VM);
  PPL ratios are the signal, not the seconds.
- Embeddings/head remain FP16/FP32 outside the dim2 artifact;
  bpw covers only the linears.
- G0 remains NOT approved: gap vs dense on unseen text,
  slow CPU decode (~1 tok/s order), heavy local model not
  proven. Next bottleneck: quality at 4 bpw on real text
  (larger/more diverse calibration) and kernel speed,
  no longer encode/moments.
