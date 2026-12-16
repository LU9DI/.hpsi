# Pre-gate purpose evidence, round 3 (2026-12-15) — NOT a gate approval

Extends `tests/test_pre_gate_purpose_evidence.py` (9 → 14 tests) with
evidence that depends on no B3.6/G9 definition and invents no criterion,
against the already-defined format contract (`docs/hpsi_format.md`:
mathematical location, bounded reads, metadata-only summaries):

- `locate()` oracle: for all 256 elements, bytes at the returned
  `payload_offset` in the raw file equal the element bytes.
- Item straddling a block boundary (`block_size=6`, f32 element 1 =
  bytes 4..8) reads exactly the 2 overlapping blocks (12 payload
  bytes); a short last block adds only its 4 bytes.
- `iter_tensor_blocks` is lazy/incremental: 0 payload bytes at
  creation, 64 after the first block, full tensor only when drained.
- Invalid access (out-of-range/rank/bool coords, flat index, range,
  block, unknown tensor) raises `KeyError` with 0 payload bytes read;
  zero-length range at EOF returns `b""` reading nothing.
- `metadata()` is payload-free and consistent: sorted tensor order,
  `file_length` exact, block counts sum, and every block's
  `payload_offset`/`crc32` matches its `block_summary`.

Limitations: synthetic in-memory fixtures only; CRC-32 integrity, not
cryptographic authenticity; no real-model, performance, or compression
claim. This approves no gate: R-2 is not declared closed (owner
decision), B3.6 remains undefined/blocked (no criterion invented),
G9 remains blocked by owner decision until R-2 + B3.6 close, and
there is no general GO.
