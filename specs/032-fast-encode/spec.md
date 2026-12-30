# Feature 032 — fast encode without losing PPL

Origin: Feature 031 (Pythia-1.4b) dim2 PPL-512 3,180 vs INT4
3,440, decode 1,50×, prefill 2,63×, same memory; but dim2
encode 874 s + moments 789 s vs INT4 332 s. D-15 G0 NOT approved
(eval 512, encode, CPU/numpy). Bottleneck: encode.

## Scope

- Profile where the time goes (moments / k-means++ / Lloyd /
  label encode / refinement / scale fit) on real
  Pythia-410m shapes, declaring what is synthetic.
- Optimize the encoder-side path in `hpsi/codec.py` without changing the
  representation, rate, or format: vectorization (avoid "skinny"
  dim=2 matmul against reference BLAS), buffer caching/reuse,
  eliminating matrix-sized copies/tiles, declared working precision
  where it changes. Reduced sampling only if
  declared and measured (sample/iter/cal), never hidden.
- Measure on Pythia-410m (model/artifact outside Git): full optimized
  dim2 encode vs the 030 base (332 s, same shared
  VM — the ratio within the same round is the signal when
  possible), kernel PPL-512 vs 029 (dim2 3,842; INT4
  4,285), equal bpw/artifact, weight MSE.
- Moments: measure the calibration forward; if calibration tokens are
  reduced, declare it and confirm PPL.
- No cost, nothing deleted, no push/PR/merge/release/
  visibility/force-push. Short local commit.

## Requirements

- FR-001: the fast path's labels check against the reference
  (float64 brute force) in a synthetic test: high agreement
  and weighted distortion no worse beyond a declared tolerance.
- FR-002: representation/artifact identical in structure (uint8
  codes, fp16 codebooks/scales, same bpw); kernel untouched.
- FR-003: per-stage times + total encode + PPL recorded in
  `benchmarks/results/feature032.{json,md}`, with loadavg, CPUs,
  and limits (CPU/numpy, shared VM, eval 512).
- FR-004: synthetic smoke without a real model in the benchmark.

## Acceptance criterion

- AC-001: 410m dim2 encode substantially faster
  (target ≥2× vs a comparable base) with PPL-512 showing no regression beyond
  the declared noise (≤ +0,02 vs 3,842) — or an honest result
  if it does not reach it. G0 remains not approved absent new evidence
  (a larger eval and moving off CPU/numpy remain open).
