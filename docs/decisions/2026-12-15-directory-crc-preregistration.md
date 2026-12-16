# Directory integrity (proposal A) — pre-registration (2026-12-15)

Owner directive 2026-12-15: "faça o que você e o GPT decidirem".
Proposal A from `2026-12-15-pregate-purpose-evidence-5.md` is adopted
and implemented under the criteria below, registered before the code
change. This approves no gate, declares no GO, and does not close R-2
or B3.6 by itself.

## Problem (measured, round 5)

Exhaustive single-bit sweep of a 728 B container: 65 flips in the
tensor directory (name bytes, same-size dtype byte) were silently
accepted with changed metadata; block-directory `block_id` flips were
accepted as inert. Directories had no checksum.

## Design (zero byte growth)

- Writer emits format **0.2**: header flag bit 0 set
  (`FLAG_DIRECTORY_CRC32`), header `reserved` field (offset 60, u32)
  reused as `CRC-32(tensor_dir_bytes ‖ block_dir_bytes)` over the
  exact stored directory bytes, in that logical order regardless of
  file offsets. Header CRC-32 covers flag + directory CRC as before.
  Layout, offsets and file length are unchanged.
- Flag bit 0 is mandatory-feature signalling: a pre-0.2 reader
  rejects unknown flags and `reserved != 0`, so it fails closed on
  0.2 containers and never misreads them (the flag closes the
  `directory_crc == 0` corner where reserved alone would pass).
- New reader, by minor version:
  - `minor <= 1` (legacy): flag must be 0 and reserved must be 0,
    exactly as before; no directory CRC exists to verify. Legacy
    containers stay readable (with the round-5 limitation, inherent
    to those bytes).
  - `minor == 2`: flag must be exactly bit 0; directory CRC verified
    at open, before either directory is parsed and before any payload
    byte is read. Mismatch: `ChecksumError`.
  - `minor > 2` (future optional additions): unknown flag bits still
    rejected; if bit 0 is set the directory CRC is verified the same
    way, if clear reserved must be 0. Unreferenced-gap tolerance for
    newer minors is unchanged.
- Downgrade resistance (accidental-corruption class): flipping a 0.2
  header to minor <= 1 leaves flag bit 0 set, which legacy rules
  reject; clearing the flag or zeroing reserved breaks the header
  CRC, and a header-CRC-fixed minor-2/flag-0 header is rejected as
  missing the mandatory feature. CRC-32 is corruption detection, not
  authenticity: an attacker who recomputes CRCs is out of scope, as
  with header/payload CRCs today; provenance signing covers that.

## Acceptance criteria (tests, before/after)

1. Round-trip: writer output is 0.2/flag/reserved=dir-CRC by raw
   parse; same length and offsets as the legacy layout for identical
   inputs; `build_container` == `write_container` bytes; empty and
   multi-tensor containers verify and read byte-exact.
2. Legacy: a hand-built 0.1 container (flag 0, reserved 0) opens,
   verifies and reads byte-exact under the new reader.
3. Old-reader fail-closed: 0.2 header carries flag != 0 (and
   reserved = dir CRC), the two fields pre-0.2 readers reject.
4. Corruption: any single-bit flip in either directory, the flag,
   reserved, or minor downgrade variants above is rejected at open
   (`HpsiError`) with 0 payload bytes read; exhaustive single-bit
   sweep now shows 0 silently-accepted metadata changes (only the
   defined newer-minor skip may remain accepted-identical).
5. Directory-entry reordering without CRC update is rejected;
   with directory + header CRCs recomputed it stays semantically
   inert (entries are self-describing), as pinned in round 6.
6. No regression: targeted container/reader/provenance/identity/CLI
   suites green; full suite run and count recorded in the result doc.

## Explicitly unchanged

No merge/deploy/release/license. R-2 closure still requires the
independent audit (done: PASS + re-audit PASS) plus a team/GPT
declaration — not declared by this slice. B3.6: no criterion
invented; retirement of the undefined mapping is recorded separately
(`2026-12-15-b36-mapping-retirement.md`) for GPT concurrence via the
bridge. G9 not executed; no general GO. CI not green (workflow 403).
