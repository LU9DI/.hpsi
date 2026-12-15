# Pre-gate purpose evidence, round 10 (2026-12-15) — NOT a gate approval

Non-int index alias fix + limits-boundary/isolation evidence; no
format or codec change, no criterion invented. Tests 33 → 36 in
`tests/test_pre_gate_purpose_evidence.py`.

## Fixed (production, minimal)

- `HpsiReader.read_block(True)` / `read_block(1.0)` and
  `block_summary(name, True)` / `(name, 1.0)` silently served block 1:
  bool/float alias int dict keys (`True == 1 == 1.0`).
  `read_tensor_block`/`locate_flat`/`read_range` already rejected
  non-int indices fail-closed; these two entry points now do the
  same (`KeyError`, no payload read). No byte/format change:
  identical containers accepted, valid int access unchanged.

## Measured

- Type-alias matrix: `True`/`1.0`/`"1"`/`None` rejected with
  `KeyError` at every public entry point (`read_block`,
  `block_summary`, `read_tensor_block`, `locate_flat`, `locate`,
  `read_item`, `read_range` start and length), 0 payload bytes read
  across all 32 rejected calls; valid reads byte-exact afterwards,
  `verify()` = 5.
- Limits boundary (FR-009 caps are inclusive): fixture exactly at
  each cap opens/verifies — file 728 B, 2 tensors, 5 blocks,
  directory 284 B, block 64 B, name 7 B, rank 2, dimension 8,
  tensor 256 B. One unit under each true value rejects with
  `LimitExceededError`, except the dimension cap, which surfaces as
  `CorruptFileError` from the shape validator (still fail-closed
  `HpsiError`; pinned as observed, error taxonomy not changed).
- Isolation: mutating returned metadata/summary/locate dicts does
  not poison the reader; tensor/block descriptors are frozen
  (`FrozenInstanceError`); mutating the writer's `bytearray` input
  after `build_container` does not change the built container
  (snapshot semantics), reads stay byte-exact.

## Important decision still awaiting owner/GPT (unchanged, rounds 5–9)

Directory integrity: option A (minor 0.2 + flag + reserved field as
CRC-32 of directories, zero byte growth, old readers fail closed)
remains the ready proposal; B major bump, C accept limitation. No
format change made pending Lucas. Round 10 does not touch that class.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim; limits evidence is one fixture at each boundary, not a proof
for all shapes. Approves no gate: R-2 not declared closed (owner
decision), B3.6 undefined/blocked (no criterion invented), G9 blocked
until R-2 + B3.6 close, no general GO. CI not green (workflow push 403).
