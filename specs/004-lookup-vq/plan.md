# Feature 004 — Plan

- Kernel: `codebook_lookup_kernel` beside `codebook_kernel` in
  `hpsi/codec.py` (production folder; no imports from `benchmarks/` or
  `tests/`). `KernelStats` gains `max_lookup_table_bytes` (default 0, so
  existing callers are unchanged).
- Accumulation layout: `yt` is `m × batch` so the gather
  `table[codes_t[g]]` reads whole table rows; the transposed codes copy
  makes each group's codes contiguous. Both choices were prototyped
  against alternatives (batch×m accumulation, blocked-group
  `take_along_axis`, chunked row-block decode) and measured before
  implementation; blocked variants were several times slower in NumPy
  and row-block decode is not lookup, so neither was adopted.
- Benchmark: `benchmarks/feature004.py` (research folder) reuses
  Feature 002's `timed`/`store_and_reload` helpers and Feature 003's
  matrix/seeds/splits. Before/after trials are interleaved (alternating
  order per round) to cancel machine drift between the two kernels.
- Tests: `tests/test_feature004.py`; benchmark smoke writes to a
  `tempfile.TemporaryDirectory` outside the repo (audit M-03;
  recorded artifacts are never rewritten by tests), full run to
  `benchmarks/results/`.
- No format, container or artifact change; no D-15 fixture involvement.
