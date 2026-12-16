# Pre-gate purpose evidence, round 47 (2026-12-16) — NOT a gate approval

Load bounds `layers` by the container tensor count (round 40), but
`write_encoded` materialised `residual_names(layers)` unbounded
before its partition check could refuse. Now fail-closed on write,
before any name is materialised or file written; no format or
codec change, no criterion invented.
Base HEAD before this round: `9028345` (local).
Round 46 push was attempted once via the connector snapshot; the
approval card expired, the action was not performed, and it was
not retried. Rounds 46-47 are local on top of remote `402170d`
until the next approved push.

## Fixed (real defect, reproduced before the fix)

- `EncodedModel(layers=2_000_000)` with no tensors took 6.3 s and
  624 MiB peak RSS in `write_encoded` before raising the partition
  ValueError: `_validate_encoded_identity` built
  `residual_names(2_000_000)` (and `effective_residual` again)
  with no bound, though the partition can never hold -- every
  layer's QKV must be coded or residual-in-raw.
- Writer validation now refuses `layers > len(reps) + len(raw)`
  with the same partition ValueError, before materialising any
  names. No file is created on refusal. A one-layer residual-QKV
  control still writes and loads.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): `layers=1` and
`layers=10**9` with no tensors refused with no file created;
one-layer residual control writes/loads. Directed run (directory
CRC + identity uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance + experimental pipeline + joint code
entropy): 151 tests OK, 6 skipped (ML-DSA absent). Wider run
(malformed + security audit + block access + provenance ML-DSA +
kernel limits): 81 OK, 11 skipped.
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
