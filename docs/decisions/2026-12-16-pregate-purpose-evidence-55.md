# Pre-gate purpose evidence, round 55 (2026-12-16) — NOT a gate approval

Non-bool `entropy_codes`/`entropy_aux` were truthiness-tested at
several write sites with no type check. Write-side validation now
pins exact `bool`; no format or codec change, no criterion
invented.
Base HEAD before this round: `68f5fa0` (local).
Rounds 46-54 push was attempted once via the connector snapshot;
the approval card expired (`approval_expired`, action not
performed) and it was not retried. Rounds 46-55 are local on top
of remote `402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- Manifest kind, spec fields and tensor loops each test the
  entropy flags' truthiness (stages/group were pinned exact int
  in round 48; the flags were not). A flipping `__bool__` wrote
  a v3 manifest over plain tensors — a container `load_encoded`
  then refused — and `"yes"`/`1` silently selected entropy.
- Pre-registered criterion: non-bool flags refuse with
  `ValueError` and no file written; exact-bool control
  write/load unchanged.
- Fix: `_validate_encoded_identity` requires
  `type(entropy_codes) is bool` and `type(entropy_aux) is bool`
  before any file is written. Encoded bytes for a valid model
  are identical; no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): flipping `__bool__` on
each flag, `"yes"`, `1`, `None` all refuse with no file;
`entropy_codes=True` control loads back scale 1.0. Before the
fix the flipping construction wrote a file `load_encoded`
refused (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 159 tests OK,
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
