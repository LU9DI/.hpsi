# Pre-gate purpose evidence, round 7 (2026-12-15) — NOT a gate approval

Exhaustive/property oracles for mathematical location and bounded
reads; no production-code, format or codec change, no criterion
invented. Tests 23 → 27 in `tests/test_pre_gate_purpose_evidence.py`.

## Measured

- Exhaustive `read_range`: all 741 (start, length) pairs of a 37 B
  tensor in 8 B blocks (incl. empty and at-end ranges) match the raw
  slice oracle, and payload bytes read equal exactly the overlapping
  blocks' stored lengths — never a non-overlapping block.
- `locate_flat` ≡ `locate(coords)` for all 120 elements of a
  (2,3,5,4) i32 tensor at block_size=30 (elements straddle blocks):
  independent unravel arithmetic, first element byte at
  `payload_offset` in the raw file, metadata-only (0 payload bytes),
  `read_item` byte-exact for every element.
- Seeded property fixture (fixed seed, synthetic): 12 tensors, mixed
  dtypes/ranks/shapes, 438 elements, 2,107 logical bytes, 167 blocks
  at block_size=13. Per tensor: block summaries tile exactly,
  summary CRC == independent `zlib.crc32` of the raw payload slice,
  payload slice == logical slice (raw codec v0), locate math for
  every element, all metadata-only; `verify()` = 167; exact tensor
  bytes; shuffled-input rebuild byte-identical.
- Interleaved/repeated mixed reads (item/range/block/tensor/locate)
  are idempotent and order-invariant; `verify()` still passes.

## Important decision still awaiting owner/GPT (unchanged, rounds 5–6)

Directory integrity: option A (minor 0.2 + flag + reserved field as
CRC-32 of directories, zero byte growth, old readers fail closed)
remains the ready proposal; B major bump, C accept limitation. No
format change made pending Lucas. Round 7 does not touch that class.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim. Approves no gate: R-2 not declared closed (owner decision),
B3.6 undefined/blocked (no criterion invented), G9 blocked until
R-2 + B3.6 close, no general GO. CI not green (workflow push 403).
