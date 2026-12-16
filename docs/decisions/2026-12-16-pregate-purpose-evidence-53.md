# Pre-gate purpose evidence, round 53 (2026-12-16) — NOT a gate approval

Coded codebooks/scales (and embedding codebooks) bypassed the
subclass-stripping every other tensor gets on write. Now routed
through `ascontiguousarray`; no format or codec change, no
criterion invented.
Base HEAD before this round: `5247828` (local).
Rounds 46-52 push was attempted once via the connector snapshot;
the approval card expired (`approval_expired`, action not
performed) and it was not retried. Rounds 46-53 are local on top
of remote `402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- `write_encoded` sent coded `rep.codebooks`/`rep.scales` and
  scaled-embedding `rep.codebooks` to `.tobytes()` directly,
  unlike codes/packed/raw/embedding scales, which go through
  `np.ascontiguousarray(...)` (stripping ndarray subclasses).
  An ndarray subclass with a lying `tobytes()`, mutated into a
  rep after construction via `object.__setattr__` (round 51
  style; internals revalidation sees honest dtype/shape/values),
  wrote 7.0 where the rep held 1.0 — silently, loading back as
  different values.
- Pre-registered criterion: write/load returns the held values
  at all three sites; unmutated control unchanged.
- Fix: the three sites now use
  `np.ascontiguousarray(...).tobytes()`, like every other
  tensor. Encoded bytes for an unchanged model are identical;
  no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): lying-`tobytes` subclass
mutated into coded codebooks+scales and embedding-head
codebooks; write/load returns 1.0 at all three sites. Before
the fix the same construction loaded back 7.0 (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 157 tests OK,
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
