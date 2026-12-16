# Pre-gate purpose evidence, round 39 (2026-12-16) — NOT a gate approval

Int/str subclass gates trusted lying comparisons and forged
`__hash__`/`__eq__` identity (mirror of rounds 33–38). Now
exact-type, fail-closed; no format or codec change, no criterion
invented.
Base HEAD before this round: `525dc8d` (local).
Round 38 was pushed this round as remote snapshot `bd3d405` over
`b96dbc5` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defects, reproduced before the fix)

- `Limits(max_tensors=EvilInt(1))`, an int subclass whose
  `__lt__` always returns False, passed `__post_init__` and made
  every `actual > cap` check False: two tensors built past
  `max_tensors=1`. Limit fields now exact `int`.
- Writer `block_size` as a lying-comparison int subclass passed
  the range gate as 0 (raw `ZeroDivisionError` in planning,
  escaping `WriterInputError`) and as 10**9 (over
  `MAX_BLOCK_SIZE`, accepted). Now exact `int`.
- Writer `mode` as a lying-comparison int subclass carried
  `0o1755` past the `0..0o777` gate and `fchmod` applied the
  sticky bit. Now exact `int`.
- Reader `locate_flat("a", EvilInt(999))` passed `0 <= 999 < 4`
  and returned a payload offset outside the tensor/file;
  forged-`__hash__`/`__eq__` int/str subclasses read block 0
  for id 999 and resolved tensor name `"zzz"` to `"a"`;
  shifting-`__iter__` coords located coord 0 but reported
  `[3]`. Reader name/id/index/coord/range gates and the coords
  container now exact-type.

## Tests

One new test in `ExactTypeInputTests`
(`tests/test_file_io_hardening.py`): all lying/forged inputs
refused, with exact-type controls (exact caps/block_size/mode
0o640 still work; exact id/name/coords/range reads unchanged).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 133 tests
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
