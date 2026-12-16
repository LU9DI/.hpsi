# Pre-gate purpose evidence, round 33 (2026-12-15) — NOT a gate approval

Subclasses could override the policy/reader gates the duck-typed
refusals (rounds 27/29) exist to enforce. Now exact-type,
fail-closed; no format or codec change, no criterion invented.
Base HEAD before this round: `9f3de48` (local).
Round 32 was pushed this round as remote snapshot `2bca55d` over
`f7e47f4` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `_checked_policy` used `isinstance`: a `ProvenancePolicy`
  subclass overriding `check()` to return `("ed25519",)` passed
  the gate and configured the hybrid downgrade away — a
  single-algorithm envelope reached crypto load instead of the
  policy refusal. Now `type(policy) is ProvenancePolicy`.
- `_checked_reader` likewise accepted an `HpsiReader` subclass
  overriding `tensors`/`read_tensor`, fabricating the payload
  the signed manifest is recomputed from, so verification could
  attest bytes no file contained. Now exact type. No legitimate
  subclass of either exists in the repo/tests.

## Tests

New `ExactTypeGateTests` in `tests/test_file_io_hardening.py`
(permissive policy subclass refused with exact-policy downgrade
control; fabricated reader subclass refused at verify/overhead).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 124 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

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
