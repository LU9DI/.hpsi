# Pre-gate purpose evidence, round 28 (2026-12-15) — NOT a gate approval

Key identity was the class name, not the class: a spoof key could
verify a forged envelope or mint one. Now isinstance against the
real backend classes, private/public distinguished; no format or
codec change, no criterion invented.
Base HEAD before this round: `ad361d6a64743b93e6d5e95a9420aacc559ff3ed`.

## Fixed (real defects, reproduced before the fix)

- `_key_algorithm` trusted `type(key).__name__` only. A spoof class
  named `Ed25519PublicKey` with attacker-chosen `public_bytes()`
  (so its fingerprint matches the envelope) and a no-op `verify()`
  passed as a pinned trusted key and verified a forged envelope;
  a spoof `Ed25519PrivateKey` with arbitrary `sign()` could mint
  one. Mirror of the round-27 duck-typed policy refusal, one layer
  down. Identity is now `isinstance` against the `cryptography`
  backend classes (subclasses still accepted, same stance as
  `Limits`/`ProvenancePolicy`).
- Private/public were interchangeable until an `AttributeError`
  leaked: public key to `sign_manifest`/`public_keys`/
  `export_private_keys`, private key to verification/
  `export_public_keys`/`key_fingerprint`. Each entry point now
  requires the correct kind, failing closed with `ProvenanceError`.
- `sign_container_file(no_clobber="false"/1)` was only refused by
  the writer after reading, hashing and signing the whole input;
  the bool check (round 26, truthiness is not consent) now runs
  before any file access.
- The round-23 malformed-envelope test stub itself relied on the
  name-spoof (same-named class, backend stubbed as `None`); it now
  presents its key class as the backend class.

## Tests

New `KeyIdentityTests` in `tests/test_file_io_hardening.py`
(forged-envelope spoof refusal + genuine-key bad-signature and
accept controls, spoof/wrong-kind matrix across sign/public_keys/
export/fingerprint + genuine controls, early `no_clobber` bool).
Directed run (directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 109 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only: a caller who deliberately pins
an attacker's real key, or signs with their own real key, still
can — this closes name-spoofed substitution, not deliberate
configuration. Crypto-present end-to-end verification is not
exercised here (`cryptography` absent; backend stubbed with
genuine distinct classes). `verify_container_file` still
CRC-streams every block first; `sign_container_file` still
materialises all tensors in RAM. Synthetic fixtures; CRC-32
integrity, not cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion
invented; not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow
push 403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
