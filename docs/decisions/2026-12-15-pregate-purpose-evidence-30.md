# Pre-gate purpose evidence, round 30 (2026-12-15) — NOT a gate approval

Malformed input was masked by the absent crypto backend, and three
helpers leaked raw `TypeError`/`ValueError` or silently accepted
non-dict input. Now refused fail-closed before crypto load; no
format or codec change, no criterion invented.
Base HEAD before this round: `0289c0fdc2040d0aaee651ef08f4c4c978854cc1`
(rounds 26–29 local on top of remote snapshot `887e700`; connector
push approval expired again with Lucas asleep, so this round is
local-only until the next approved push).

## Fixed (real defects, reproduced before the fix)

- Validation order: `generate_signing_keys`, `load_private_keys`,
  `load_public_keys` and `verify_envelope` loaded crypto before
  validating algorithm/key-file schema/envelope schema+policy, so
  in a crypto-absent environment every malformed input (None/int/
  bytes algorithm, non-dict key file, non-dict envelope, policy-
  disallowed algorithm) was reported as
  `ProvenanceUnavailableError` instead of the malformed-input
  refusal — and a caller distinguishing "bad input" from "backend
  missing" could not. Schema/algorithm/policy validation now runs
  first; schema-valid input still fails closed as unavailable
  without the backend (pinned in `test_provenance_mldsa.py`, whose
  fail-closed test previously used a malformed `{}` envelope).
- `envelope_tensor_bytes` accepted any JSON value: `None`/`"x"`/
  `[]`/`1` returned a plausible byte count for a non-envelope.
  Now requires a dict, like `sign_manifest`'s manifest gate.
- `identity.check_identity_claims` trusted its input: `None`/int
  leaked `TypeError`, a bare string/dict iterated per-character/
  per-key and leaked unpacking `ValueError`, non-str parts sorted
  into the D4 check. Now requires a list/tuple of (str, str) pairs,
  surrogates rejected, whole-message `IdentityError`; valid claims
  and the cross-entry D4 refusal unchanged.
- `identity.strict_json_loads` leaked raw `TypeError` for
  non-str/bytes input (`None`, int, list, dict); now
  `IdentityError` before parsing. str/bytes/bytearray unchanged.

## Tests

New `ValidationBeforeCryptoTests` in
`tests/test_file_io_hardening.py` (algorithm/key-file/envelope
matrices asserting refusal is not `ProvenanceUnavailableError`,
non-dict envelope bytes, identity-claims and strict-JSON type
matrices with valid controls) plus the updated fail-closed pin in
`tests/test_provenance_mldsa.py`.
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 117 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only. Crypto-present end-to-end
verification is not exercised here (`cryptography` absent);
`key_fingerprint` on a non-key still reports backend absence first
(isinstance identity needs the backend classes, round 28).
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
