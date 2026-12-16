# Pre-gate purpose evidence, round 32 (2026-12-15) — NOT a gate approval

Cast memoryviews signed the wrong byte counts, and file signing
validated after file access. Now fail-closed; no format or codec
change, no criterion invented.
Base HEAD before this round: `dda237a` (local).
Round 31 was pushed this round as remote snapshot `f7e47f4` over
`049cd082` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `sign_container_tensors` built manifest entries with
  `len(t.data)`: a cast memoryview's `len()` is its element count
  (2 for two i32s), so the signed `logical_bytes`/
  `total_logical_bytes` understated the reader's 8 and a container
  signed that way could never verify. Entries now use the gate's
  actual `nbytes`. A released memoryview leaked raw `ValueError`
  from `nbytes`; now `ProvenanceError`.
- `sign_container_file` opened/read/CRC-verified the input before
  refusing empty keys or bad claims: a missing input masked them
  behind `FileNotFoundError`. Empty-key and claims validation
  (dict-or-None, finite JSON, envelope cap; factored into
  `_checked_claims`) now runs before file access, and empty keys
  are refused in `sign_container_tensors` before payload hashing.
- `public_keys([])` silently returned `()`, unlike sign/export;
  now refused non-empty before crypto load. Key-file loading wraps
  backend key-construction failures as `ProvenanceError` instead
  of leaking backend exceptions for invalid key material.

## Tests

New `MemoryviewAndPreFileValidationTests` in
`tests/test_file_io_hardening.py` (cast-memoryview manifest bytes
via captured manifest, released memoryview, empty `public_keys`,
sign-file validation before opening a missing input).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 122 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only. Crypto-present end-to-end
verification is not exercised here (`cryptography` absent), so the
key-construction wrap is unexercised locally. Synthetic fixtures;
CRC-32 integrity, not cryptographic authenticity; raw codec only,
so no compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
