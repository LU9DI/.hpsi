# Pre-gate purpose evidence, round 42 (2026-12-16) — NOT a gate approval

Derived entropy shapes in a hostile experimental manifest were
trusted by the rANS decoders before the rep validation that would
reject them: allocation DoS / MemoryError past `load_encoded`'s
ValueError contract. Now fail-closed; no format or codec change,
no criterion invented.
Base HEAD before this round: `faff794` (local).
Round 41 was pushed this round as remote snapshot `952b889` over
`b26bb27` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A tiny container whose coded spec declared `shape=[2,2]` but
  `codes_shape=[1,100000,100000]` (valid 4-byte stream, valid
  freq table) forced `decode_plane` to allocate 9.31 GiB,
  leaking raw `MemoryError`. Aux `scales_shape`/`codebooks_shape`
  had the same shape-trust in `decode_fp16_split`, and a missing
  `codes_shape`/`scales_shape` beside its lengths leaked raw
  `KeyError`. Negative plane lengths were likewise unvalidated.
- Derived shapes must now match the spec they derive from, in
  the spec schema (still after the R-2 identity claims, so D4
  messages keep precedence): codes `(stages, m, n/dim)`, scales
  `(m, n/group)`, codebooks `(stages, K, dim)` with
  `1<=K<=256` (uint8 codes); each rANS plane length at least
  its 4-byte state, counts matching stages / lo-hi split. These
  are writer invariants, not new criteria. A genuinely large
  consistent model still allocates as before (format-inherent).

## Tests

Six cases added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`); valid empty manifest and
valid entropy-coded containers still load. Directed run
(directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance + experimental
pipeline + joint code entropy): 146 tests OK, 6 skipped
(ML-DSA absent). Wider run (malformed + security audit + block
access + provenance ML-DSA + kernel limits): 81 OK, 11 skipped.
`tests/test_entropy.py` needs pytest (absent here) and was not
run; joint code entropy covers the valid entropy path.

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
