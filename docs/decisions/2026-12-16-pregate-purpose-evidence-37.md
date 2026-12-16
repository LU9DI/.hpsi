# Pre-gate purpose evidence, round 37 (2026-12-16) — NOT a gate approval

Identity gates trusted subclass hashing/iteration (mirror of
rounds 33–36). Now exact-type, fail-closed; no format or codec
change, no criterion invented.
Base HEAD before this round: `fa8c351` (local).
Round 36 was pushed this round as remote snapshot `a3450da` over
`7e73253` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `check_unique_names([LyingHash("w", 1), LyingHash("w", 2)])`
  with a str subclass whose `__hash__` returns a forged value was
  admitted: identical names were distinct set members, so the
  R-2b duplicate gate was bypassed. Likewise
  `check_identity_claims` admitted one name claimed by two
  distinct entries (cross-claim bypass), and a list subclass with
  shifting `__iter__` showed `["a"]` to validation and
  `["a", "a"]` to the scan. Both identity gates now require exact
  `list`/`tuple` containers and exact `str` parts (JSON/internal
  callers already pass exact types); the signer keeps its
  round-35 invalid-name message via an exact-str pre-check.

## Tests

One new test in `ExactTypeInputTests`
(`tests/test_file_io_hardening.py`): lying-hash duplicate,
cross-claim and shifting-list refused, with exact-type controls
(valid passes; real duplicate/cross-claim keep whole messages).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 131 tests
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
