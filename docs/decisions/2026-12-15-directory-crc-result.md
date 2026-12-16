# Directory CRC-32 (proposal A) — result (2026-12-15)

Implemented per pre-registration
(`2026-12-15-directory-crc-preregistration.md`, committed before the
code change) under owner delegation. Approves no gate, declares no
GO, does not close R-2 or execute G9.

## Change

- `hpsi/format.py`: `FORMAT_MINOR = 2`, `FLAG_DIRECTORY_CRC32 = 1`,
  `directory_crc32(tensor_dir, block_dir)`.
- `hpsi/writer.py`: emits 0.2 + flag bit 0 + reserved = directory
  CRC-32. Buffer writer fills directories then header; streaming
  writer CRCs the block directory as written and rewrites the
  placeholder header (peak memory unchanged). Output bytes identical
  between both writers.
- `hpsi/reader.py`: legacy minor <= 1 requires flag 0 / reserved 0
  (unchanged rules, legacy containers readable); minor 2 requires
  flag bit 0 and verifies the directory CRC at open before parsing
  either directory or reading any payload; newer minor with flag
  bit 0 verified identically, unknown flag bits still rejected.
- `docs/hpsi_format.md`: v0.2 contract. Golden hashes updated in
  `tests/test_writer_single_buffer.py`; malformed-directory tests now
  recompute CRCs so parser validation, not the checksum, is what
  they exercise (`fix_directory_crc` test helper).

## Evidence

- Zero byte growth: 0.2 output has same length/offsets as legacy;
  only header bytes 6–11 and 56–63 differ. Downgrading the header
  to 0.1 reproduces the pre-0.2 golden SHA-256 hashes exactly
  (all three block sizes), proving layout/payload bytes unchanged.
- Exhaustive single-bit sweep (728 B fixture, 5,824 flips): **all
  rejected** `HpsiError`; silent-metadata class 65 → 0, inert
  block_id flips now detected, header CRC covers the minor byte.
- Byte/burst sweep: 0 accepted non-noop mutations.
- Every directory byte flip: `ChecksumError` at open, 0 payload
  bytes read. Downgrade variants (minor 1 with flag, minor 2 without
  flag, unknown flag bit, zeroed/wrong reserved, future minor with
  wrong CRC) all fail closed; legacy 0.1 and future-minor flag-less
  containers read byte-exact. Empty container round-trips.
- Directory-entry reordering rejected without CRC update; inert
  with recomputed CRCs (self-describing entries, as before).
- Tests: new `tests/test_directory_crc.py` (6 tests); targeted
  suites (directory CRC, pre-gate evidence, container, block access,
  malformed, security audit, writer single-buffer, file-IO
  hardening, identity, CLI, provenance) green — 137 tests in the
  final targeted run. Full discover run: 658 tests, the only
  remaining errors are 2 pre-existing environment failures
  (`test_entropy`/`test_function_style_discovery` import `pytest`,
  not installed here); the 10 format-related failures it surfaced
  were fixed and re-run green above. CI still not green (workflow
  push 403), so no CI claim.

## Limitations

CRC-32 detects accidental corruption, not tampering — recomputing
CRCs defeats it, as with header/payload CRCs; provenance signing is
the authenticity layer. Legacy 0.1 containers keep the round-5
limitation inherent to their bytes. Pre-0.2 readers cannot read 0.2
containers (fail-closed by design, never misread). Synthetic
fixtures only; no compression/performance/real-model claim.

## Status

`format 0.2 directory CRC implemented + tested`, `B3.6 mapping
retired` (separate record, GPT concurrence via bridge), `R-2 not
declared closed here` (independent audit PASS + re-audit PASS;
declaration proposed to GPT), `G9 not executed`, `no general GO`,
no merge/deploy/release/license.
