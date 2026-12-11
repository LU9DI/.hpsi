# Feature 006 — Plan

- Representation and kernels in `hpsi/codec.py` (production; no imports
  from `benchmarks/` or `tests/`), beside the Feature 004 lookup
  kernel. `ScaledCodebookRepresentation` wraps codes + codebook +
  fp16 scales `(m, n/group)` + shape/dim/group.
  `fit_group_scales` decodes in row chunks (256 rows) so no dense
  `m × n` decode exists even encoder-side; `normalize_groups` is a
  plain reshape/RMS/divide on the encoder's matrix.
- Kernel: `scaled_codebook_lookup_kernel` mirrors
  `codebook_lookup_kernel` (codes transpose inside the kernel, `m ×
  batch` fp32 accumulator, one `K × batch` table at a time) with an
  outer loop over scale groups and an inner loop over the
  `group/dim` subvector groups, accumulating into a reused `m ×
  batch` buffer that is scaled once per scale group. Prototyped at
  4096×4096, batch 64, random codes/scales (kernel timing only):
  unscaled lookup median ≈226 ms, per-subvector multiply ≈396 ms
  (1.75×), grouped accumulation ≈243 ms (1.07×) in the calmer runs of
  a noisy VM; grouped accumulation adopted, per-subvector multiply
  rejected. The extra buffer is one more `m × batch` fp32 array
  (1 MiB at batch 64), disclosed via tracemalloc peak.
- Benchmark: `benchmarks/feature006.py` (research folder) reuses
  Feature 004's `interleaved`/`kernel_stats` and Feature 002's
  `store_and_reload`, Feature 003's matrix/seeds/splits and VQ dim 4
  training/encoding. Four kernels interleaved in one run: unscaled
  lookup, scaled post-hoc, scaled normalized, INT2. Group-size
  sensitivity (post-hoc group 256/512) reuses the same codes/codebook
  and reports error + container bytes only (kernel structure is
  identical, fewer scale multiplies). Encode times reported per
  variant; post-hoc fit time reported separately and included in its
  total.
- Tests: `tests/test_feature006.py`; benchmark smoke writes to a
  `tempfile.TemporaryDirectory` outside the repo (audit M-03;
  recorded artifacts are never rewritten by tests), full run to
  `benchmarks/results/`.
- No container/format change (scales are one more raw tensor in the
  existing container); no D-15 fixture involvement.
