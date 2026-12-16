# Pre-gate purpose evidence, round 48 (2026-12-16) — NOT a gate approval

Top-level manifest `stages`/`group` were unchecked on both sides.
Now fail-closed on load and write; no format or codec change, no
criterion invented.
Base HEAD before this round: `5074df1` (local).
Rounds 46-47 push was attempted once via the connector snapshot;
the approval card expired, the action was not performed, and it
was not retried. Rounds 46-48 are local on top of remote
`402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A manifest with `stages`/`group` missing, `-1`, `0`, `"x"`,
  `1.5` or `True` loaded as a model, and `write_encoded` emitted
  the same values into the manifest. The writer always emits
  both fields (defaults 5/128) and `quantize_model_embeddings`
  reads `manifest["stages"]`, so a missing value leaked raw
  KeyError downstream and an invalid one fed codec training
  nonsense, past the ValueError contract.
- Pre-registered criterion: exact int >= 1 on both sides, writer
  refuses before any file is written, valid control unchanged.
  `_check_manifest_schema` (load) and
  `_validate_encoded_identity` (write) now enforce it with the
  same message. Test fixture `BASE` now carries the writer's
  `stages`/`group`, as every real container does.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): missing/None/-1/0/"x"/1.5/
True for each of `stages`/`group` refused on load and on write
(no file created); default control writes/loads with 5/128
intact. The new test failed before the fix (`stages=None`
loaded). Directed run (directory CRC + identity uniqueness +
container + file-IO hardening + CLI fuzz/positive-int/provenance
+ experimental pipeline + joint code entropy): 152 tests OK,
6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + provenance ML-DSA + kernel limits):
81 OK, 11 skipped.
`tests/test_entropy.py` needs pytest (absent here) and was not
run; joint code entropy covers the valid entropy path.

## Limitations pinned (not waived)

Programmatic-API hardening only. Crypto-present end-to-end
verification is not exercised here (`cryptography` absent).
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
