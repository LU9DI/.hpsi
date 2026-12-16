# Pre-gate purpose evidence, round 35 (2026-12-16) — NOT a gate approval

Str-subclass fields could mutate what validation approved (mirror of
rounds 33/34). Now exact-type, fail-closed; no format or codec
change, no criterion invented.
Base HEAD before this round: `4d52ee6` (local).
Round 34 was pushed this round as remote snapshot `44ae3b6` over
`9a222e0` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- Tensor `name` as a str subclass overriding `encode()` validated
  as `"good"` yet wrote `hpsi.provenance.envelope` into the tensor
  directory — the reserved-name gate (R-2a) bypassed without
  `allow_reserved_names`, and the reader accepted the result.
  `is_valid_tensor_name` now requires exact `str` (reader names
  from file are already exact str).
- Tensor `dtype` as a str subclass with shifting `__eq__` passed
  the `DTYPE_IDS` membership gate in writer/signer, then leaked a
  raw `KeyError` at directory build (or could select a different
  dtype id). Both gates now require exact `str`.

## Tests

Two new tests in `ExactTypeInputTests`
(`tests/test_file_io_hardening.py`): forged-encode name refused at
writer/signer with exact-str control; shifting-eq dtype refused at
writer/signer.
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 128 tests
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
