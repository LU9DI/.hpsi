# Pre-gate purpose evidence, round 24 (2026-12-15) — NOT a gate approval

Non-finite numbers (NaN/Infinity) are no longer accepted or
emitted as "JSON" anywhere on the provenance/identity path; no
format or codec change, no criterion invented.
Base HEAD before this round: `185c2aa1e68bd8bc3bd021fb1d58aa2231476a18`.

## Fixed (real defects, reproduced before the fix)

- Python's JSON parser accepts the non-JSON tokens `NaN`,
  `Infinity`, `-Infinity` and overflow literals (`1e999` -> inf),
  so `identity.strict_json_loads` — the "strict" parser for the
  provenance envelope, key files and the experimental manifest —
  accepted all of them. It now refuses via `parse_constant` and a
  finite-checking `parse_float` with `IdentityError`
  ("non-finite JSON number ..."), before identity checks.
  Controls unchanged: `1e308` and `-0.0` still parse.
- The mirror encode gap: `_canonical_json` emitted bare
  `NaN`/`Infinity` tokens (invalid JSON for strict parsers), and
  `sign_container_tensors` accepted NaN/inf claims, minting an
  envelope that could never verify — NaN != NaN in the
  manifest-match comparison. `_canonical_json` now uses
  `allow_nan=False`; every caller already wraps the resulting
  `ValueError` as `ProvenanceError` (`sign_manifest`,
  `verify_envelope`, `envelope_tensor_bytes`), and
  `sign_container_tensors` refuses non-finite/circular claims
  before hashing/crypto, like oversized/too-deep claims.

## Tests

New `NonFiniteJsonTests` in `tests/test_file_io_hardening.py`
(strict-loads token/overflow matrix + finite controls, envelope
with NaN claims refused at parse, CLI NaN key file rc 1, sign
non-finite claims refused before crypto, `envelope_tensor_bytes`
refusals + finite control). Directed run (pre-gate evidence +
directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance): 143 tests OK,
6 skipped (ML-DSA absent). Wider run (malformed + security audit
+ block access + experimental pipeline + provenance ML-DSA):
82 OK, 11 skipped.

## Limitations pinned (not waived)

Crypto-present end-to-end verification is not exercised here
(`cryptography` absent). Previously minted envelopes carrying
NaN/Infinity tokens (only producible by the old signer with
non-finite claims, and never verifiable) are now refused at
parse instead of at manifest match — same fail-closed outcome,
earlier. `verify_container_file` still CRC-streams every block
first (bounded memory, unbounded time within reader limits);
`sign_container_file` still materialises all tensors in RAM.
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
