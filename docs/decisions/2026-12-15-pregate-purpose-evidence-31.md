# Pre-gate purpose evidence, round 31 (2026-12-15) — NOT a gate approval

The signer did not mirror the writer's TensorInput gate, and two
validation paths still loaded crypto first. Now fail-closed before
hashing/crypto; no format or codec change, no criterion invented.
Base HEAD before this round: `76795768239eae24ee8069c78972edeefc8a880d`.
Rounds 26–30 were pushed this round as remote snapshot `049cd082`
over `887e700` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `sign_container_tensors` trusted TensorInput fields: `data`
  str/None/int leaked raw `TypeError`, `shape="x"` raw `ValueError`,
  and invalid name/dtype/shape, data-length mismatch or the
  reserved `hpsi.experimental.manifest` name would be hashed and
  signed into a manifest for a container the writer itself refuses
  to write. Now mirrors the writer gate (valid name, known dtype,
  bytes-like data, shape logical bytes == data length, reserved
  names refused whole-message) before hashing/crypto; duplicate
  and pre-existing-envelope messages unchanged.
- `sign_manifest` loaded crypto before validating the manifest or
  the empty-key case, so NaN/surrogate manifests and `[]` keys were
  masked as `ProvenanceUnavailableError` where the backend is
  absent (round 30 missed this entry point). Validation now runs
  first; a manifest the JSON round trip rewrites (int keys ->
  strings, tuples -> lists) is refused instead of silently signing
  a different manifest than the caller passed. Schema-valid input
  still fails closed as unavailable without the backend.
- `export_private_keys([])` was masked the same way (crypto loaded
  before the non-empty check `export_public_keys` already did
  first); now refused as empty before crypto load.

## Tests

New `SignerTensorGateTests` in `tests/test_file_io_hardening.py`
(malformed tensor-field matrix + valid control, manifest/export
validation-before-crypto matrix).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 119 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only. Crypto-present end-to-end
verification is not exercised here (`cryptography` absent);
signer tensor gate uses default limits like the writer default.
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
