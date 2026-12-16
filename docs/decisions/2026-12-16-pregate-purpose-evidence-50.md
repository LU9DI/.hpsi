# Pre-gate purpose evidence, round 50 (2026-12-16) — NOT a gate approval

Coded-rep and raw value types were unchecked on write.
Now fail-closed on write; no format or codec change, no
criterion invented.
Base HEAD before this round: `31ad4db` (local).
Rounds 46-49 push was attempted once via the connector snapshot;
the approval card expired, the action was not performed, and it
was not retried. Rounds 46-50 are local on top of remote
`402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- Load constructs exactly scaled_additive coded reps and f16
  raw tensors, but `write_encoded` accepted any value types:
  an INT or foreign-object coded rep leaked raw AttributeError
  from `_manifest` (`rep.dim`/`rep.shape`), a list raw value
  likewise (`arr.shape`), and a big-endian f16 raw array wrote
  silently, loading back as different values (bytes
  reinterpreted native-endian: 1.0/2.0 became ~3.6e-6/3.8e-6).
- Pre-registered criterion: writer refuses before any file is
  written unless every coded rep is
  `ScaledAdditiveRepresentation` and every raw value is an
  ndarray of exact native float16 dtype; valid control
  unchanged. `_validate_encoded_identity` (write) now enforces
  it. Load needed no change (it already constructs/checks
  exactly those types).

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): INT/object coded rep,
list/float32/big-endian-f16 raw refused on write (no file
created), scaled coded rep + native f16 raw control writes/
loads with values intact. The new test failed before the fix
(raw AttributeError on write). Directed run
(directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance + experimental
pipeline + joint code entropy): 154 tests OK, 6 skipped
(ML-DSA absent). Wider run (malformed + security audit +
block access + provenance ML-DSA + kernel limits): 81 OK,
11 skipped.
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
