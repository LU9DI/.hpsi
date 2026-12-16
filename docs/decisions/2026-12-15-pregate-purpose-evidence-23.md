# Pre-gate purpose evidence, round 23 (2026-12-15) — NOT a gate approval

Hostile provenance-envelope field types no longer crash
verification with a traceback; no format or codec change, no
criterion invented.
Base HEAD before this round: `63238e14efd9355f2be0cf6f80e650181c8a4b58`.

## Fixed (real defects, reproduced before the fix)

- A parsed envelope can carry an unhashable `key_fingerprint`
  (`[]`/`{}` — plain JSON). `verify_envelope` used it as a dict
  key in the pinned-key lookup, raising raw `TypeError`, which
  the CLI does not catch: in a crypto-present environment
  `verify-provenance` died with a traceback instead of
  `error: ...` + rc 1 (reproduced with the crypto backend stubbed,
  since ML-DSA/`cryptography` is absent here and the unavailable-
  crypto refusal otherwise masks the path). Non-string
  fingerprints are now `ProvenanceError("malformed signature
  entry")` before the lookup.
- Round 22's pinned limitation, closed: a programmatically built
  manifest that is not plain JSON (nesting past the interpreter
  limit, bytes/set values, circular refs) leaked raw
  `RecursionError`/`TypeError`/`ValueError` from canonical
  encoding in `verify_envelope`, and the same from
  `envelope_tensor_bytes`. Both now refuse with `ProvenanceError`
  ("... is not JSON data"), mirroring `sign_manifest`. A parsed
  envelope cannot carry non-JSON values and round 22 already
  bounds its nesting at parse time, so no legitimate envelope
  changes behaviour; the ordinary-size control is unchanged.

## Tests

New `ProvenanceMalformedTypeTests` in
`tests/test_file_io_hardening.py` (unhashable/non-string
fingerprint matrix, deep/bytes/set/circular manifest,
`envelope_tensor_bytes` refusals + size control; crypto backend
stubbed only to reach the pre-signature malformed paths in this
crypto-absent environment). Directed run (pre-gate evidence +
directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance): 138 tests OK,
6 skipped (ML-DSA absent). Wider run (malformed + security audit
+ block access + experimental pipeline + provenance ML-DSA):
82 OK, 11 skipped.

## Limitations pinned (not waived)

Crypto-present end-to-end verification is not exercised here
(`cryptography` absent; the stub covers only paths that run
before any signature check, and no signature is verified by
these tests). Caller-supplied trusted keys of wrong types still
fail with their own errors — that is caller error, not hostile
artifact input. `verify_container_file` still CRC-streams every
block first (bounded memory, unbounded time within reader
limits); `sign_container_file` still materialises all tensors in
RAM. Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
