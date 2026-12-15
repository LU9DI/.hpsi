# Pre-gate purpose evidence, round 13 (2026-12-15) — NOT a gate approval

Name contract + unknown-name matrix + iterator/verify evidence; no
format, codec or production change, no criterion invented. Tests
42 → 45 in `tests/test_pre_gate_purpose_evidence.py`; directed run
with `test_directory_crc` + `test_identity_uniqueness`: 72 tests OK.
Base HEAD before this round: `f8e7307d583d69c0cbfc9c2f915cd3a95ceae4af`.

## Measured

- Name boundary exact: 128-char name accepted and read back
  byte-exact, 129 rejected; `a/b`, `a b`, embedded NUL, `.`, `..`
  and trailing-newline names all reject with `WriterInputError` at
  write time (no path-traversal/log-injection name reaches a
  container).
- Case/prefix variants are distinct tensors: `W`, `w`, `w2` coexist
  and read back their own bytes (no case folding, no prefix match).
- Unknown tensor name: all nine name-taking entry points (`tensor`,
  `read_tensor`, `read_tensor_block`, `iter_tensor_blocks`,
  `locate`, `locate_flat`, `read_range`, `read_item`,
  `block_summary`) fail closed with `KeyError`, with zero payload
  bytes read (counting handle unchanged after open).
- Partially consumed `iter_tensor_blocks` iterator fails closed with
  `ValueError` after `close()` (never silent/truncated bytes);
  `verify()` is idempotent (4, then 4) and does not disturb a
  subsequent byte-exact `read_tensor`.

## Limitations pinned (not waived)

Name charset is ASCII-only by design (non-ASCII names rejected,
round 11) — a stated contract, not a bug fix pending. Unknown-name
and closed-handle failures raise `KeyError`/`ValueError`, not
`HpsiError` subtypes; callers must handle them. Synthetic fixtures;
CRC-32 integrity, not cryptographic authenticity; raw codec only, so
no compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
