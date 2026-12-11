# Feature 005 — Plan

- Kernel: `additive_lookup_kernel` beside `additive_kernel` in
  `hpsi/codec.py` (production folder; no imports from `benchmarks/` or
  `tests/`). It mirrors `codebook_lookup_kernel` (Feature 004):
  `yt` is `m × batch` so each gather `table[codes_t[s, g]]` reads whole
  table rows; the transposed codes copy (`stages × groups × m` uint8)
  makes each stage/group code row contiguous and is built inside the
  kernel so its cost is timed. `KernelStats` is reused unchanged
  (`max_lookup_table_bytes` already exists from Feature 004);
  `groups_processed` counts input groups, as in the slab kernel, not
  group×stage pairs.
- Loop order: group outer, stage inner, one `K × batch` table alive at
  a time. Prototyped at 4096×4096, batch 64, random codes/codebooks
  (kernel timing only, 5 interleaved trials) against no-transpose
  strided gathers and stage-outer transposed gathers: transpose +
  group-outer had the lowest median for both 2 and 4 stages, so it was
  adopted; the alternatives were not.
- Benchmark: `benchmarks/feature005.py` (research folder) reuses
  Feature 004's `interleaved`/`kernel_stats` helpers and Feature 002's
  `store_and_reload`, with Feature 003's matrix/seeds/splits and
  additive training/encoding exactly as in Feature 003 (greedy stage
  training, seed 404 + stage, 2 refinement passes). Before/after
  trials are interleaved (alternating order per round) per variant.
  Both variants are encoded in the same run; encode time is reported,
  not hidden.
- Tests: `tests/test_feature005.py`; benchmark smoke writes to a
  `tempfile.TemporaryDirectory` outside the repo (audit M-03;
  recorded artifacts are never rewritten by tests), full run to
  `benchmarks/results/`.
- No format, container or artifact change; no D-15 fixture involvement.
