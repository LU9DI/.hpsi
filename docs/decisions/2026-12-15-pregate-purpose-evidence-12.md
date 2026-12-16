# Pre-gate purpose evidence, round 12 (2026-12-15) — NOT a gate approval

Use-after-close + writer input matrix + padding evidence; no format,
codec or production change, no criterion invented. Tests 39 → 42 in
`tests/test_pre_gate_purpose_evidence.py`; directed run with
`test_directory_crc` + `test_identity_uniqueness`: 69 tests OK.

## Measured

- Use-after-close: double close harmless; payload entry points
  (`read_block`/`read_tensor`/`read_item`/`verify`) fail closed with
  `ValueError` from the closed handle, never silent bytes.
- Writer matrix: `block_size` 0/-1/`True`/`64.0`/67108865, duplicate
  tensor name, empty name, data-length mismatch and unknown dtype all
  reject with `WriterInputError` before any container is produced.
- Empty tensor list builds a valid reproducible container: `verify()`
  returns 0, metadata has no tensors, unknown name raises `KeyError`.
- Non-zero alignment padding (byte before first payload flipped):
  opens and reads byte-exact, `verify()` rejects with
  `CorruptFileError` — padding is not a hidden-data channel for a
  verifying caller.

## Limitations pinned (not waived)

Directory-only views (`metadata`/`locate`/`block_summary`, zero-length
`read_range`) keep serving the parsed directory after close; they
touch no payload byte. Payload reads after close raise bare
`ValueError`, not an `HpsiError` subtype — fail-closed, but callers
catching only `HpsiError` must also handle closed-handle misuse.
Padding is checked by `verify()`, not at open (opening stays
header+directories only), so a non-verifying reader does not detect
non-zero padding; served payload bytes remain CRC-guarded either way.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim. Approves no gate: R-2 not declared closed, B3.6 mapping
retired (no credit, no criterion invented), OD-01 ratification
pending, G9 not executed/reopened, no final/general GO. CI not green
(workflow push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md` (options table +
joint team+GPT recommendation, awaiting Lucas).
