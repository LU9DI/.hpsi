# Pre-gate purpose evidence, round 4 (2026-12-15) — NOT a gate approval

Extends `tests/test_pre_gate_purpose_evidence.py` (14 → 18 tests) against
the already-defined v0.1 contract (`docs/hpsi_format.md`); depends on no
B3.6/G9 definition and invents no criterion:

- Raw header/byte-accounting oracle (independent parse): magic/version/
  flags/reserved, header CRC-32 with field zeroed, declared length exact,
  directories inside file, first payload 8-aligned, blocks contiguous,
  intervals non-overlapping and covering every byte except <8 B of zero
  padding. Conformity fix: format doc said "8-byte-aligned payloads";
  implementation (writer comment) aligns only the first payload, blocks
  then contiguous — doc wording corrected, no format/code change.
- All 6 dtypes (u8/i8/f16/f32/i32/i64): `locate()` math exact with
  0 payload bytes, `read_item` exact reading only overlapping blocks
  (i64 element straddles two 4 B blocks).
- Versioning fail-closed: newer minor accepted (optional additions),
  unknown major / unknown flag bits → `UnsupportedVersionError`,
  reserved ≠ 0 → `CorruptFileError` (header CRC recomputed per mutation).
- Writer rejects out-of-contract inputs: rank 0, zero dimension,
  rank 9, logical-byte mismatch, unknown dtype (`WriterInputError`).

Limitations: synthetic in-memory fixtures only; CRC-32 integrity, not
cryptographic authenticity; no real-model/performance/compression claim.
Approves no gate: R-2 not declared closed (owner decision), B3.6
undefined/blocked (no criterion invented), G9 blocked until R-2 + B3.6
close, no general GO. Remaining known restriction: CI not green
(workflow push 403 until owner grants Workflows permission).
