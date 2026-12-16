# Pre-gate purpose evidence, round 49 (2026-12-16) — NOT a gate approval

Coded-embedding kind per name was unchecked on both sides.
Now fail-closed on load and write; no format or codec change, no
criterion invented.
Base HEAD before this round: `1168939` (local).
Rounds 46-48 push was attempted once via the connector snapshot;
the approval card expired, the action was not performed, and it
was not retried. Rounds 46-49 are local on top of remote
`402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A scaled_additive `embed_in` (kinds swapped, or both scaled)
  wrote via `write_encoded` and loaded via `load_encoded`, then
  `forward` leaked raw AttributeError from `_EmbedLookup`
  (`rep.bits`), past the ValueError contract. Producers always
  emit embed_in INT (lookup has no activation;
  `encode_model`/`quantize_model_embeddings`), while `_forward`
  supports an INT or scaled head, so only embed_in is pinned.
  A foreign head rep object likewise leaked AttributeError from
  `_embed_spec` during write.
- Pre-registered criterion: embed_in exactly INT on both sides,
  head INT|scaled_additive, writer refuses before any file is
  written, valid controls (INT+scaled producer shape, INT+INT
  forward-supported) unchanged. `_check_manifest_specs` (load)
  and `_validate_encoded_identity` (write) now enforce it with
  the same message.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): swapped/both-scaled/
foreign-head refused on write (no file created), crafted
scaled-embed_in container refused on load, both controls
write/load with payload intact (44/32). The new test failed
before the fix (no ValueError raised on write). Directed run
(directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance + experimental
pipeline + joint code entropy): 153 tests OK, 6 skipped
(ML-DSA absent). Wider run (malformed + security audit +
block access + provenance ML-DSA + kernel limits): 81 OK,
11 skipped.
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
