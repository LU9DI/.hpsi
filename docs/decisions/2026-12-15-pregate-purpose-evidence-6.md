# Pre-gate purpose evidence, round 6 (2026-12-15) — NOT a gate approval

Corruption sweep extended beyond round 5 single-bit flips; no format/
codec change, no criterion invented. Tests 20 → 23 in
`tests/test_pre_gate_purpose_evidence.py`, same 728 B 2-tensor fixture.

## Measured

- Byte corruption: every offset XOR 0xFF / set 0xFF / zeroed
  (1,691 non-noop mutations): 1,667 rejected (`HpsiError`, fail-closed,
  no unhandled crash), 24 accepted byte-identical — all inert
  `block_id` label bytes. 0 silent payload, 0 silent metadata:
  stronger corruption makes round-5's silent name/dtype class invalid
  (rejected) instead of renamed/reinterpreted. The single-bit silent
  class itself remains pinned by round 5.
- Zero-bursts 4/8/16/64 B at every offset: 2,583 non-noop, all
  rejected. Total round-6 non-noop mutations: 4,274, 0 silent-wrong.
- Block payload swap (same tensor), cross-tensor prefix swap and
  block duplication: all `ChecksumError` on `verify()`; under swap,
  untouched tensor/blocks stay byte-exact (isolation).
- Per-block isolation matrix: corrupting each of the 5 blocks in turn
  fails exactly that block (`ChecksumError`); every other block of
  every tensor reads byte-exact; `verify()` fails closed each time.
- Block-directory entry reordering is semantically inert (entries are
  self-describing): verifies and reads byte-identical — pinned, not a
  silent-corruption class.

## Important decision still awaiting owner/GPT (unchanged, round 5)

Directory integrity: option A (minor 0.2 + flag + reserved field as
CRC-32 of directories, zero byte growth, old readers fail closed)
remains the ready proposal; B major bump, C accept limitation. No
format change made pending Lucas. Round 6 narrows the exposure:
only single-bit-class name/dtype flips are silent; byte/burst damage
to the directory is already detected.

Limitations: synthetic fixture; CRC-32 integrity, not cryptographic
authenticity; no real-model/performance/compression claim. Approves no
gate: R-2 not declared closed (owner decision), B3.6 undefined/blocked
(no criterion invented), G9 blocked until R-2 + B3.6 close, no general
GO. CI not green (workflow push 403).
