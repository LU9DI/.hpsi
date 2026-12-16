# Pre-gate purpose evidence, round 51 (2026-12-16) — NOT a gate approval

Rep internals were trusted on write once the rep type checked
out. Now revalidated on write; no format or codec change, no
criterion invented.
Base HEAD before this round: `3e43eb6` (local).
Rounds 46-50 push was attempted once via the connector snapshot;
the approval card expired, the action was not performed, and it
was not retried. Rounds 46-51 are local on top of remote
`402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- Rep constructors validate internals and kernels re-check them
  (codec: a representation mutated through `object.__setattr__`
  must still fail deterministically), but `write_encoded`
  trusted the rep type alone (round 50): big-endian
  codebooks/scales mutated in after construction wrote
  silently, loading back as different values (1.0/2.0 became
  ~3.6e-6/3.8e-6; same for an INT embedding's scales), a
  mutated `shape` produced a container `load_encoded` refused,
  and uint16 codes leaked a writer error mid-serialisation.
- Pre-registered criterion: writer revalidates every
  coded/embedding rep's internals (via the base class, so a
  subclass cannot waive it) and refuses before any file is
  written; valid control unchanged.
  `_validate_encoded_identity` (write) now enforces it. Load
  needed no change (it constructs reps, whose constructors
  validate).

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): big-endian
codebooks/scales, uint16 codes, mutated shape (coded) and
big-endian INT scales (embedding) refused on write (no file
created); unmutated coded + embedding reps control writes/
loads with values intact. The new test failed before the fix.
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 155 tests OK,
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
