# Feature 027 — Plan

- Codec in `hpsi/codec.py`, reusing `normalize_groups` (006),
  weighted additive training/encode (009), and the grouped-kernel pattern
  of `scaled_codebook_lookup_kernel` (006) with a stage loop (005).
  No new training code: the novelty is the composition
  normalize → train/encode → LS scale fit, and the corresponding
  representation/kernel.
- Benchmark `benchmarks/feature027.py`: in-house NumPy forward of
  GPT-NeoX (parallel residual, partial rotary 0,25), byte-level BPE
  from the official `tokenizer.json` (roundtrip checked), fixture with
  size+SHA-256 checked before use (as in 024). Calibration:
  diagonal moments of each linear's real inputs, captured
  on a text distinct from the evaluation text. Dense decode only to measure
  quality in the benchmark; the kernel path is measured separately with
  `KernelStats`/tracemalloc.
- Tests `tests/test_feature027.py` (unittest, no model): kernel vs
  reference, LS monotonicity, row heterogeneity, validation,
  zero matrix, benchmark smoke in a temporary directory.
- Honest rate: bpw = 8·(codes+codebooks+scales)/weights. In a small
  model the codebook weighs heavily (24 matrices × stages × 256×8×2 B);
  also compare against INT's bpw (packed+scales).
