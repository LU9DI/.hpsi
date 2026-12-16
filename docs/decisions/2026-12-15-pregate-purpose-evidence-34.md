# Pre-gate purpose evidence, round 34 (2026-12-15) — NOT a gate approval

Subclasses could mutate validated inputs/caps after the isinstance
gates (mirror of round 33). Now exact-type, fail-closed; no format
or codec change, no criterion invented.
Base HEAD before this round: `39d55a7` (local).
Round 33 was pushed this round as remote snapshot `9a222e0` over
`2bca55d` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `sign_container_tensors`/`_plan_container` used isinstance for
  `TensorInput`: a subclass whose `data` property returned 4 bytes
  at validation and 8 at hashing reached crypto load with a
  manifest signing `logical_bytes=4` over the 8-byte hash —
  inconsistent, never verifiable. Now `type(t) is TensorInput`.
- `Limits` (reader/writer) and `KernelLimits` (codec) likewise: a
  subclass property valid during `__post_init__` could return inf
  caps when read, disabling the allocation limits the gates exist
  to enforce. Now exact type. No legitimate subclass of any of
  these exists in the repo/tests.

## Tests

New `ExactTypeInputTests` in `tests/test_file_io_hardening.py`
(shifting-data tensor subclass refused at signer/writer;
shifting-cap Limits/KernelLimits subclasses refused).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 126 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA + kernel limits): 86 OK, 11 skipped.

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
