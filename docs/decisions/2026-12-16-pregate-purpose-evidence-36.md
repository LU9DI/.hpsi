# Pre-gate purpose evidence, round 36 (2026-12-16) — NOT a gate approval

Subclass fields could mutate what validation approved (mirror of
rounds 33–35). Now exact-type / true-buffer, fail-closed; no
format or codec change, no criterion invented.
Base HEAD before this round: `d37c84d` (local).
Round 35 was pushed this round as remote snapshot `7e73253` over
`44ae3b6` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `ProvenancePolicy(allowed_algorithms=(Shift("ed25519+mldsa65"),))`
  with a str subclass whose `__eq__` also matched
  `ed25519+mldsa44` validated as mldsa65, yet `check()`'s
  membership test accepted mldsa44 — the weaker hybrid the exact
  allow-list never configured passed (downgrade). `_algorithm_components`
  now requires exact `str` (envelope algorithms from JSON are
  already exact str; a forged `split()` likewise cannot invent
  components).
- Signer length gate used `len(t.data)`, which dispatches to a
  bytes/bytearray subclass `__len__`: a subclass claiming 2 over
  8 real bytes passed the shape gate and would sign
  `logical_bytes=2` over the 8-byte hash — inconsistent, never
  verifiable (mirror of round 34; writer already plans from a
  view). The gate now reads `memoryview(t.data).nbytes`, the
  true buffer length.

## Tests

Two new tests in `ExactTypeInputTests`
(`tests/test_file_io_hardening.py`): shifting-eq algorithm refused
at policy construction and `check()` with exact-str control;
lying-`__len__` bytes/bytearray refused at signer before crypto
with honest-length control.
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 130 tests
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
