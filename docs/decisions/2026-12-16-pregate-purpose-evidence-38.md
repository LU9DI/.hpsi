# Pre-gate purpose evidence, round 38 (2026-12-16) — NOT a gate approval

Container gates trusted subclass `__iter__`/`__len__` (mirror of
rounds 33–37). Now exact-type, fail-closed; no format or codec
change, no criterion invented.
Base HEAD before this round: `1b65f48` (local).
Round 37 was pushed this round as remote snapshot `b96dbc5` over
`a3450da` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `ProvenancePolicy(allowed_algorithms=ShiftAlg())`, a list
  subclass whose `__iter__` first yields `ed25519+mldsa65` then
  `ed25519+mldsa44`, validated as mldsa65 and stored mldsa44:
  `check("ed25519+mldsa44")` passed — the weaker hybrid never
  configured (downgrade). Container now exact `list`/`tuple`.
- Writer tensors as a list subclass with lying `__len__=1`
  iterated two tensors past `Limits(max_tensors=1)` and built.
  Container now exact `list`/`tuple`.
- Tensor shape as a list subclass with shifting `__iter__`
  validated `(4,)` in `shape_logical_bytes`, then the writer's
  `tuple(shape)` stored `(8,)` over 4 logical bytes — a container
  the reader itself rejects. Shape container and dims now exact
  `list`/`tuple`/`int` (dtype exact `str` at the same gate).
- Signer tensors as a shifting-`__iter__` list showed a valid
  `TensorInput` to the exact-type `any()` gate, then materialised
  a `TensorInput` subclass (shifting `data`) and reached crypto
  load. Container now exact `list`/`tuple`.

## Tests

One new test in `ExactTypeInputTests`
(`tests/test_file_io_hardening.py`): all four shifting/lying
containers refused, with exact-type controls (policy list still
allows mldsa65 and rejects mldsa44; exact shape list builds;
exact two-tensor list still hits the count cap).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 132 tests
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
