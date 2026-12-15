# Pre-gate purpose evidence, round 8 (2026-12-15) — NOT a gate approval

Block independence and logical-view invariance; no production-code,
format or codec change, no criterion invented. Tests 27 → 30 in
`tests/test_pre_gate_purpose_evidence.py`.

## Measured

- Out-of-order/subset reassembly: 3 tensors (101 B u8, 140 B f32,
  66 B f16; 21 blocks at block_size=16) fetched in seeded shuffled
  order and placed at each summary `logical_offset` reassemble
  byte-exact, reading each payload byte exactly once (307 B).
  Fetching only even-index blocks yields exactly those slices, gaps
  untouched, and reads only the subset's bytes — blocks are
  independently addressable units, no hidden whole-tensor read.
- Independent readers: two handles interleaved, one over a copy with
  the last payload byte flipped — corrupted reader fails `verify()`,
  intact reader verifies (5 blocks) and reads byte-exact before and
  after; closing one does not affect the other; payload read on a
  closed reader fails closed (`ValueError`).
- Logical view invariant across block sizes 1, 7, 64 and 4096
  (larger than tensor): builds reproducible per size, tensor/item
  bytes and `locate` byte_offset (248 for w[8,6]) identical,
  block_index/offset_in_block follow each size's math, `verify()`
  counts match ceil divisions.

## Important decision still awaiting owner/GPT (unchanged, rounds 5–7)

Directory integrity: option A (minor 0.2 + flag + reserved field as
CRC-32 of directories, zero byte growth, old readers fail closed)
remains the ready proposal; B major bump, C accept limitation. No
format change made pending Lucas. Round 8 does not touch that class.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim. Approves no gate: R-2 not declared closed (owner decision),
B3.6 undefined/blocked (no criterion invented), G9 blocked until
R-2 + B3.6 close, no general GO. CI not green (workflow push 403).
