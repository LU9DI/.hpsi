# Pre-gate purpose evidence, round 46 (2026-12-16) — NOT a gate approval

Coded embeddings are both-or-none on load (round 44), but
`write_encoded` still accepted one coded embedding (or a foreign
embedding name) and produced a container `load_encoded` then
refused. Now fail-closed on write, before any file is written; no
format or codec change, no criterion invented.
Base HEAD before this round: `bb35121` (local).
Round 45 was pushed this round as remote snapshot `402170d` over
`4134d4c` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defect, reproduced before the fix)

- `EncodedModel(embed_reps={EMBED_NAMES[0]: rep})` wrote a v2
  container successfully; `load_encoded` refused it ("coded
  embeddings must be exactly both EMBED_NAMES"). Same for a
  foreign name (`{"a": rep}`). The writer-side identity validation
  already claimed to mirror load so `write_encoded` cannot produce
  a container `load_encoded` rejects; the embeddings clause was
  missing there.
- `_validate_encoded_identity` now also requires coded embeddings
  to be exactly both `EMBED_NAMES` when any are present, raising
  the same ValueError as load. No file is created on refusal.
  Both coded still writes and loads (payload 32 for the 4x4 INT4
  control).

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): one-embedding (either name)
and foreign-name writes refused with no file created; both-coded
control writes/loads with payload 32. Directed run (directory CRC
+ identity uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance + experimental pipeline + joint code
entropy): 150 tests OK, 6 skipped (ML-DSA absent). Wider run
(malformed + security audit + block access + provenance ML-DSA +
kernel limits): 81 OK, 11 skipped.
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
