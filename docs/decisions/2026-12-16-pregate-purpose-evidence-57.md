# Pre-gate purpose evidence, round 57 (2026-12-16) — NOT a gate approval

Rep `shape`/scalar fields were revalidated (round 51) but not
pinned to exact types on write, unlike stages/group (round 48),
entropy flags (round 55) and layers (round 56). Write-side
validation now pins them; no format or codec change, no
criterion invented.
Base HEAD before this round: `ba62806` (local).
Rounds 46-56 push was attempted once via the connector snapshot;
the approval card expired (`approval_expired`, not performed)
and it was not retried. Rounds 46-57 are local on top of remote
`402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- `_validate` reads `rep.shape` via `__getitem__`, but the
  manifest serialises `list(rep.shape)` via `__iter__`: a tuple
  subclass mutated in after construction (round 51 style) with a
  lying `__iter__` validated as (4, 4) yet wrote shape
  [999, 999] — a container `load_encoded` then refused.
- Pre-registered criterion: non-exact rep shape/scalars refuse
  with `ValueError` and no file written, on coded and embedding
  reps; exact-int control write/load unchanged.
- Fix: `_validate_encoded_identity` requires exact
  tuple-of-exact-ints `shape` and exact-int `dim`/`group`/`bits`
  (the manifest-serialised rep fields; constructors already
  normalise them to exact types) before any file is written.
  Encoded bytes for a valid model are identical; no
  format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): lying-`__iter__` shape on
a coded rep and on an embedding rep, and an int-subclass `dim`,
all refuse with no file; exact control loads back shape (4, 4),
scale 1.0. Before the fix the coded lying shape wrote a
container load refused (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 161 tests OK,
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
