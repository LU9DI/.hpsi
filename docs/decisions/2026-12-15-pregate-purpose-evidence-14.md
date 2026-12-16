# Pre-gate purpose evidence, round 14 (2026-12-15) — NOT a gate approval

Directory-immutability fix + malformed-input matrices; no format or
codec change, no criterion invented. Tests 45 → 48 in
`tests/test_pre_gate_purpose_evidence.py`; directed run with
`test_directory_crc` + `test_identity_uniqueness` + `test_container`:
84 tests OK. Wider reader-consumer run (malformed, security audit,
block access, file-IO hardening, single-buffer writer, provenance,
CLI fuzz/positive-int/provenance, synthetic/real fixtures): 121 tests
OK, 17 skipped. Base HEAD before this round:
`2d20a40527a45fb05a63ac0ee009e024d5c86d93`.

## Fixed (real defect found by probing)

- `HpsiReader.tensors`/`blocks` were public mutable lists and
  `verify()`/`metadata()` iterate them: `reader.blocks.clear()` made
  `verify()` return 0 on a corrupt file — a false integrity
  assurance — and `metadata()` report an empty directory. They are
  now tuples (descriptors were already frozen). One test updated
  (`reader.tensors == ()`); all in-repo consumers iterate/index only.
  This is a public type change list → tuple, fail-closed direction.
- Non-str/unhashable tensor names (`["w"]`, `b"w"`, `None`, …) and
  non-sequence coords (`None`, `1`, `"ab"`, dict) leaked `TypeError`;
  now `KeyError` like unknown names, zero payload bytes read. List
  coords remain accepted.

## Measured (pinned, no change)

- `Limits` rejects bool/float/zero/negative caps; duck-typed limits
  rejected by reader (`TypeError`) and writer (`WriterInputError`),
  so caps cannot be silently disabled.
- Writer rejects scalar shape `()`, zero dims, bool/float/str dims
  and non-bytes-like data with `WriterInputError`.

## Limitations pinned (not waived)

In-process hostile code can still reassign `reader.blocks` wholesale
or touch private state — Python has no real encapsulation; the fix
removes the accidental/one-call neutering path, not a sandbox claim.
Synthetic fixtures; CRC-32 integrity, not cryptographic authenticity;
raw codec only, so no compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
