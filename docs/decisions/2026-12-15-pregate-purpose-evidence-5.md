# Pre-gate purpose evidence, round 5 (2026-12-15) — NOT a gate approval

Proactive slice (owner directive: generate ideas, anticipate blockers).
Extends `tests/test_pre_gate_purpose_evidence.py` (18 → 20 tests);
depends on no B3.6/G9 definition, invents no criterion, changes no
format/code.

## Measured: exhaustive single-bit corruption sweep

2-tensor container, 728 B, all 5,824 single-bit flips, each opened +
`verify()` + all tensors read:

- 5,668 (97.3%) rejected, always `HpsiError` (no unhandled crash).
- 0 flips silently yield wrong payload bytes (header CRC-32, block
  directory cross-validation and per-block payload CRC-32 hold).
- 91 accepted-identical: block_id label bytes (unique but semantically
  inert) and the minor-version byte (defined optional-addition skip).
- **65 silently accepted with changed metadata** — all in the tensor
  directory, which has no checksum: name bytes (silent rename) and
  dtype byte f32↔i32 (silent same-size reinterpretation). Test pins
  this class exactly: any new silent class fails; fixing it fails the
  pin and forces this doc to be updated.
- Every truncation (all 728 prefix lengths) and extension rejected.

## Important decision ready for owner/GPT (not executed unilaterally)

Directory integrity gap above. Options, measured against v0.1 contract:

- **A (recommended): minor 0.2 + flag bit 0 + header reserved field
  reused as CRC-32(tensor_dir ‖ block_dir).** Zero byte growth; old
  readers fail closed (unknown flag + reserved≠0 already rejected);
  new readers verify directories at open. Cost: golden vectors and
  writer/reader change; containers written by new writer unreadable by
  old readers (fail-closed, never misread).
- B: major bump with explicit directory CRC fields. Cleaner layout,
  same incompatibility, more churn; reserve for a batch of breaks.
- C: accept limitation; rely on provenance signing where authenticity
  matters. CRC is corruption detection, not authenticity, either way;
  but silent rename/reinterpretation is exactly the accidental-
  corruption class the rest of the format already detects.

No format change made pending owner/GPT decision.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; no real-model/performance/compression claim. Approves no
gate: R-2 not declared closed (owner decision), B3.6 undefined/blocked
(no criterion invented), G9 blocked until R-2 + B3.6 close, no general
GO. Remaining known restriction: CI not green (workflow push 403 until
owner grants Workflows permission).
