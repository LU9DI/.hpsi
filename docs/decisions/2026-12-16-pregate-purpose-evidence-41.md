# Pre-gate purpose evidence, round 41 (2026-12-16) — NOT a gate approval

Manifest references absent from the container, a missing
`residual`, and a missing/unknown embedding `kind` leaked raw
`KeyError` past `load_encoded`'s ValueError contract. Now
fail-closed; no format or codec change, no criterion invented.
Base HEAD before this round: `adecc1a` (local).
Round 40 was pushed this round as remote snapshot `b26bb27` over
`12d7c1d` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- Manifest without `residual` leaked raw `KeyError` at the
  partition check (`check_unique_names` saw the `.get` default,
  the partition read `manifest["residual"]` directly). Absence is
  now schema-refused; a non-list `residual` keeps
  `check_unique_names`' exact IdentityError message.
- Embedding spec with missing `kind` leaked raw `KeyError`;
  unknown `kind` (`"bogus"`, `123`) was never validated and fell
  into the scaled-additive tensor lookups, leaking
  `KeyError: unknown tensor 'a.codes'` — the unknown-kind check
  sat behind those lookups. `kind` now must be `int` or
  `scaled_additive` in the spec schema (still after the R-2
  identity claims, so D4 messages keep precedence).
- A manifest referencing tensors absent from the container
  (coded/raw derived tensors, v4 aux freq tables) leaked
  `reader.tensor`'s raw `KeyError`, although the docstring
  promises ValueError when the manifest does not describe the
  container exactly. Lookups now refuse as ValueError naming the
  missing tensor.

## Tests

Seven cases added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`); valid empty manifest still
loads. Directed run (directory CRC + identity uniqueness +
container + file-IO hardening + CLI fuzz/positive-int/provenance
+ experimental pipeline): 139 tests OK, 6 skipped (ML-DSA
absent). Wider run (malformed + security audit + block access +
provenance ML-DSA + kernel limits): 81 OK, 11 skipped.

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
