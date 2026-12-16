# Pre-gate purpose evidence, round 56 (2026-12-16) — NOT a gate approval

`layers` was isinstance-checked only on write, unlike
stages/group (exact int, round 48), the entropy flags (exact
bool, round 55) and load (exact int already). Write-side
validation now pins exact `int`; no format or codec change, no
criterion invented.
Base HEAD before this round: `7e6847e` (local).
Rounds 46-55 push was attempted once via the connector snapshot;
the service restarted mid-call, read-back showed remote still
`402170d` (not performed) and it was not retried. Rounds 46-56
are local on top of remote `402170d` until the next approved
push.

## Fixed (real defect, reproduced before the fix)

- An `int` subclass with lying `__gt__`/`__lt__` bypassed the
  round-47 bound (`layers` cannot exceed coded+raw count) and
  materialised `residual_names(300_000)` (~1.1 s measured)
  before the partition check refused it — the resource cost
  round 47 closed for exact ints, reopened via subclass.
- Pre-registered criterion: non-exact-int `layers` refuse with
  `ValueError` and no file written; exact-int control
  write/load unchanged.
- Fix: `_validate_encoded_identity` requires
  `type(layers) is int` (bool included in refusal, as before)
  before any file is written. Encoded bytes for a valid model
  are identical; no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): lying-comparison int
subclass at 300_000 and 0, `True`, `1.0`, `"1"`, `None` all
refuse with no file; exact-int control loads back raw 1.0.
Before the fix the 300_000 subclass spent ~1.1 s materialising
names before refusal (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 160 tests OK,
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
