# Pre-gate purpose evidence, round 11 (2026-12-15) — NOT a gate approval

Post-open mutation (TOCTOU) + writer/coords contract evidence; no
format, codec or production change, no criterion invented. Tests
36 → 39 in `tests/test_pre_gate_purpose_evidence.py`; directed run
with `test_directory_crc` + `test_identity_uniqueness`: 66 tests OK.

## Measured

- Payload mutated after open: `read_block`/`read_tensor`/`read_item`/
  `verify` on the affected block raise `ChecksumError`; unaffected
  block/element stay byte-exact (per-block isolation holds post-open).
- Truncation after open (inside block 0): affected and later blocks
  raise `TruncatedFileError`, including via `verify()`.
- Extension beyond the parsed length after open is inert: `verify()`
  and reads stay exact (reader serves only the parsed layout).
- Writer contract: scalar shape `()`, zero dimension, non-ASCII name,
  bool/float dimensions all reject with `WriterInputError` before any
  container is produced; a strided `memoryview` input is snapshotted
  by value (later backing mutation does not change the container).
- Coords matrix: `True`/`1.0`/`"1"`/wrong-rank/out-of-range/negative
  coords raise `KeyError` at `locate` and `read_item`; list coords
  accepted; context manager closes the handle even on exception.

## Limitation pinned (not waived)

Directories are parsed once at open: mutating directory bytes after
open is not re-detected by `verify()` (payload CRCs still guard every
served byte, so no silent payload). Reopening the mutated bytes is
rejected by the 0.2 directory CRC. A caller needing directory
freshness must reopen; no revalidation API is claimed.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim. Approves no gate: R-2 not declared closed, B3.6 mapping
retired (no credit, no criterion invented), OD-01 ratification
pending, G9 not executed/reopened, no final/general GO. CI not green
(workflow push 403; local green ≠ CI green).
