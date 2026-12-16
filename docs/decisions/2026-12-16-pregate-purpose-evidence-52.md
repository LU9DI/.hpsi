# Pre-gate purpose evidence, round 52 (2026-12-16) — NOT a gate approval

Entropy cache was keyed by name alone and went stale on rep
swap. Now content-fingerprinted; no format or codec change, no
criterion invented.
Base HEAD before this round: `04a9b90` (local).
Rounds 46-51 push was attempted once via the connector snapshot;
the service restarted during the call and a read-back confirmed
remote still at `402170d` (action not performed); it was not
retried. Rounds 46-52 are local on top of remote `402170d`
until the next approved push.

## Fixed (real defect, reproduced before the fix)

- `EncodedModel._entropy_cache` keyed streams by tensor name
  only. Computing `linears_payload_bytes` populated it;
  replacing a rep in the public, mutable `reps` dict then wrote
  the OLD entropy-coded codes silently — a rep swapped from
  codes 0 to codes 1 loaded back as 0. Same staleness applied
  to aux (scales/codebooks) streams and pooled aux frequencies,
  and a poisoned cache entry was trusted as-is.
- Pre-registered criterion: cached streams must reflect current
  rep contents — swap under `entropy_codes` and under
  `entropy_aux` writes/loads the new values, a poisoned cache
  entry is recomputed, unswapped control unchanged.
- Fix: cache entries carry a blake2b content fingerprint
  (shape + dtype + bytes; aux entries also fingerprint all
  reps' scales/codebooks, since pooled frequencies feed them)
  and are recomputed on any mismatch. Encoded bytes for an
  unchanged model are identical; no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): cache populated via
`linears_payload_bytes`, rep swapped (codes 0→1 under
`entropy_codes`; scales 1.0→2.0 under `entropy_aux`), write/load
returns the new values; poisoned cache entry recomputed. The
new test failed before the fix (`[0] != [1]`).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 156 tests OK,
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
