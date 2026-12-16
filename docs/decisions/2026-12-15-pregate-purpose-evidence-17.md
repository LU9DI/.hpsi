# Pre-gate purpose evidence, round 17 (2026-12-15) — NOT a gate approval

Writer non-regular destination fixed; no format or codec change, no
criterion invented. Base HEAD before this round:
`8e6dba75ddbbbc9c13331a6e79738d79bbe8cc99`.

## Fixed (real defect found by probing)

- `write_container(<existing FIFO>, ...)` returned success and the
  atomic temp+rename silently destroyed the FIFO node, replacing it
  with a regular file. The reader (B-07), CLI extract and key-file
  paths already refuse non-regular files; the writer did not, so a
  mistyped or pre-planted destination path could delete a FIFO,
  device or socket node in a writable directory. `write_container`
  now `lstat`s the destination before any temp file exists and
  raises `WriterInputError` for an existing non-regular,
  non-symlink destination (directories included, with a clear error
  instead of a late `os.replace` failure). Documented behaviour is
  unchanged otherwise: an existing regular file is rewritten
  atomically keeping its mode, and a symlink destination is replaced
  itself, never followed.

## Tests

New `WriterNonRegularDestinationTests` in
`tests/test_file_io_hardening.py` (FIFO refused and preserved, no
temp litter; directory refused; regular-rewrite and
symlink-replaced-itself controls). Directed run (pre-gate evidence +
directory CRC + identity uniqueness + container + file-IO hardening
+ CLI fuzz/positive-int/provenance): 118 tests OK, 6 skipped
(ML-DSA absent in this environment). Wider run (malformed +
security audit + block access): 64 OK.

## Limitations pinned (not waived)

The `lstat` check is a path check: a hostile local process racing
it can still swap the destination between check and rename (same
residual class as rounds 15-16; not a sandbox claim). Writing over
an existing regular file remains intended, documented behaviour.
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim. A broken-pipe on CLI stdout still surfaces as
Python's default `BrokenPipeError` (rc 120, observed while probing);
not changed here.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
