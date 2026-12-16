# Pre-gate purpose evidence, round 58 (2026-12-16) — NOT a gate approval

Scaled rep `stages` is a derived property serialised into the
manifest but was not pinned to the validated stage count on
write, unlike shape/scalars (round 57). Write-side validation
now pins it; no format or codec change, no criterion invented.
Base HEAD before this round: `3e50b75` (local).
Rounds 46-57 push was attempted once via the connector snapshot
and approved: remote `437b33d` over `402170d`, no force/merge.
Round 58 is local on top of remote `437b33d` until its push.

## Fixed (real defect, reproduced before the fix)

- `_validate_encoded_identity` revalidates rep internals via the
  base class (round 51), but the manifest serialises
  `rep.stages`: a `ScaledAdditiveRepresentation` subclass
  overriding the `stages` property to 999 validated yet wrote
  manifest stages=999 over 1-stage tensors — a container
  `load_encoded` then refused ("stages mismatch with manifest").
- Pre-registered criterion: lying `stages` refuses with
  `ValueError` and no file written, on coded and scaled-head
  reps; exact-int control write/load unchanged.
- Fix: after base-class revalidation, scaled reps must have
  exact-int `stages` equal to `codes.shape[0]` before any file
  is written. Encoded bytes for a valid model are identical;
  no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): lying-`stages` subclass
on a coded rep and on a scaled embedding head, both refuse
with no file; exact control loads back stages 1, scale 1.0.
Before the fix the coded lying stages wrote a container load
refused (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 162 tests OK,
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
