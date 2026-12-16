# Pre-gate purpose evidence, round 40 (2026-12-16) — NOT a gate approval

Hostile experimental-manifest structure was trusted by
`load_encoded`. Now schema-checked fail-closed; no format or codec
change, no criterion invented.
Base HEAD before this round: `af68e6e` (local).
Round 39 was pushed this round as remote snapshot `12d7c1d` over
`bd3d405` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- Manifest `layers=-1` loaded as a model: `residual_names(-1)` is
  empty, so the residual/coded QKV partition check passed vacuously.
  A huge `layers` (e.g. 10**9) made `residual_names()` materialise
  that many strings before the partition check could refuse it
  (allocation DoS from a small manifest). `layers` now must be an
  exact int within `0..tensor_count` (each layer needs at least one
  QKV tensor in the container).
- Non-object manifest (`[1,2]`, `"x"`), missing `coded`, non-object
  `coded`/`raw`/`embeddings` sections and float `layers` leaked raw
  `AttributeError`/`KeyError`/`TypeError` past `load_encoded`'s
  documented ValueError contract. Top-level schema now checked
  before identity claims.
- Malformed coded/embedding specs (missing fields, bool `dim`,
  missing `bits`) and non-list/bool raw shapes likewise leaked raw
  errors or reached the decoders; spec schema now checked after
  the R-2 identity claims, so identity collisions keep their exact
  D4/duplicate messages even when the colliding spec is malformed.

## Tests

One new test in `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): 16 malformed manifests
refused as ValueError, valid empty manifest still loads.
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline): 139 tests OK, 6 skipped (ML-DSA absent).
Wider run (malformed + security audit + block access + provenance
ML-DSA + kernel limits): 81 OK, 11 skipped. (`test_entropy`
needs pytest, absent here; pre-existing, unrelated.)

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
