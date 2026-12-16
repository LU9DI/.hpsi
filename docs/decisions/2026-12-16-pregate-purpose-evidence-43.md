# Pre-gate purpose evidence, round 43 (2026-12-16) — NOT a gate approval

Manifest kind and per-spec entropy flags were independent on load,
though the writer derives kind from them: a kind/spec mismatch
silently undercounted the stored payload. Now fail-closed; no
format or codec change, no criterion invented.
Base HEAD before this round: `f2f8b4b` (local).
Round 42 was pushed this round as remote snapshot `0a5e713` over
`952b889` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A v3 manifest whose coded spec had no `entropy_lengths` (plain
  codes/codebooks/scales tensors, 12 stored bytes) loaded with
  `stored_linears_payload_bytes=0`: plain parts are only counted
  under entropy, and nothing checked kind against the flags the
  writer derives it from (v3 = entropy codes, v4 = + aux,
  embeddings => v2+). The honest-payload number could be zeroed
  by relabelling the manifest kind.
- Spec schema (still after the R-2 identity claims, so D4
  messages keep precedence) now requires `entropy_lengths`
  present iff kind is v3/v4, `aux_lengths` present iff v4, and
  no embeddings under v1. Writer invariants, not new criteria;
  valid v1 plain containers still load as before.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): v3/v4 plain parts, v1/v2
entropy spec, v3 aux spec, v1 embeddings refused; v1 plain
control loads. Directed run (directory CRC + identity uniqueness
+ container + file-IO hardening + CLI fuzz/positive-int/
provenance + experimental pipeline + joint code entropy): 147
tests OK, 6 skipped (ML-DSA absent). Wider run (malformed +
security audit + block access + provenance ML-DSA + kernel
limits): 81 OK, 11 skipped. `tests/test_entropy.py` needs pytest
(absent here) and was not run; joint code entropy covers the
valid entropy path.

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
