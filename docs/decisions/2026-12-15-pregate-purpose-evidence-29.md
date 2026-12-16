# Pre-gate purpose evidence, round 29 (2026-12-15) — NOT a gate approval

Duck-typed containers leaked raw `TypeError`/`AttributeError` at the
provenance entry points instead of failing closed. Now refused with
`ProvenanceError` before crypto/file access; no format or codec
change, no criterion invented.
Base HEAD before this round: `6b4ebd1a13f2fc31e021b5d70b0b27f8edb283b3`
(rounds 26–28 local on top of remote snapshot `887e700`; connector
push approval expired again with Lucas asleep, so this round is
local-only until the next approved push).

## Fixed (real defects, reproduced before the fix)

- Key collections were trusted to be iterables of keys:
  `public_keys(None)`, `export_public_keys(None)` and
  `verify_envelope(env, 123)` leaked raw `TypeError`; a bare
  string/dict iterated per-character/per-key into the key-identity
  gate. `_checked_key_collection` now refuses
  `None`/int/str/bytes/dict with `ProvenanceError` at
  `public_keys`, `export_private_keys`, `export_public_keys`,
  `sign_manifest`, `verify_envelope`, `sign_container_tensors`,
  `sign_container_file` and `verify_container_file` (the last two
  before any file access). Generators keep working, materialised
  once; trusted `None` keeps the pinned-keys refusal.
- `sign_container_tensors` trusted duck tensors: `None`/str/list of
  `object()`/dicts leaked `AttributeError` on `.name`, and a duck
  with `name`/`shape`/`dtype`/`data` would be hashed and signed
  before the writer's `TensorInput` gate refused it. Tensors must
  now be a list/tuple of real `TensorInput`, mirroring the writer.
- `verify_container_reader`/`provenance_overhead_bytes` trusted a
  duck reader, leaking `AttributeError` on `.tensors`; both now
  require a real `HpsiReader` (subclasses accepted, same stance as
  `Limits`/`ProvenancePolicy`/keys).

## Tests

New `EntryPointIdentityTests` in `tests/test_file_io_hardening.py`
(key-collection matrix across sign/export/verify + generator and
trusted-`None` controls, tensor/reader duck matrix + real-tensor
and real-reader controls, collection check before file access).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 112 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only: a caller who deliberately pins an
attacker's real key, or signs with their own real key, still can.
Crypto-present end-to-end verification is not exercised here
(`cryptography` absent). `verify_container_file` still CRC-streams
every block first; `sign_container_file` still materialises all
tensors in RAM. Synthetic fixtures; CRC-32 integrity, not
cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
