# Pre-gate purpose evidence, round 2 (2026-12-15) — NOT a gate approval

Extends `tests/test_pre_gate_purpose_evidence.py` (4 → 9 tests) with
evidence that depends on no B3.6/G9 definition and invents no criterion:

- Multi-tensor uneven partition: 40 B + 56 B at `block_size=16` tile
  exactly (short 8 B last blocks, no gap/overlap), summaries read
  0 payload bytes, `verify()` = 7 blocks, tensors round-trip exact.
- Reproducibility is input-order invariant: `[a, b]` and `[b, a]`
  builds are byte-identical.
- Cross-block `read_range` (bytes 14..20) reads only the 2 overlapping
  blocks (32 payload bytes), never the third block.
- Corruption isolation: flipping one payload byte in block `a[1]`
  raises `ChecksumError` for that block and for `verify()`, while
  `a[0]` and the whole other tensor stay readable and exact.
- Mathematical location oracle: all 60 coordinates of shape
  (3, 5, 4) f32 at `block_size=28` match independent row-major
  arithmetic (flat index, byte offset, block index, offset in block),
  with 0 payload bytes read.

Limitations: synthetic in-memory fixtures only; CRC-32 integrity, not
cryptographic authenticity; no real-model, performance, or compression
claim. This approves no gate: R-2 is not declared closed (owner
decision), B3.6 remains undefined/blocked (no criterion invented),
G9 remains blocked by owner decision until R-2 + B3.6 close, and
there is no general GO.
