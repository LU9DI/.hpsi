# Pre-gate purpose evidence, round 44 (2026-12-16) — NOT a gate approval

The both-embeddings check sat only on v2, so partial or foreign
coded embeddings under v3/v4 silently undercounted the honest
embeddings payload. Now fail-closed; no format or codec change,
no criterion invented.
Base HEAD before this round: `22eab38` (local).
Round 43 was pushed this round as remote snapshot `c1f1784` over
`0a5e713` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A v3 manifest coding only `gpt_neox.embed_in.weight` (int spec,
  16 stored bytes) with `embed_out.weight` raw (32 bytes) loaded
  with `embeddings_payload_bytes=16`: the property sums
  `embed_reps` alone when any exist, and the exact-both check
  existed only for v2. A foreign embedding name (`a`) likewise
  dropped both raw embeddings (64 bytes) from the count.
- Spec schema (still after the R-2 identity claims, so D4
  messages keep precedence) now requires coded embeddings to be
  exactly both `EMBED_NAMES` under every kind (both-or-none,
  writer/quantize invariant). Valid both-coded v3 containers
  still load and count both.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): v3/v4 one-coded-one-raw,
v3 foreign name, v2 one-coded refused; both-coded v3 control
loads with payload 32. Directed run (directory CRC + identity
uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance + experimental pipeline + joint
code entropy): 148 tests OK, 6 skipped (ML-DSA absent). Wider
run (malformed + security audit + block access + provenance
ML-DSA + kernel limits): 81 OK, 11 skipped.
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
