# PQ sealed artifacts (opt-in)

Status: implemented as a library slice, **not wired into the
container format or loader**; unsealed artifacts are byte-identical
to before and no gate (G0/G9/FINAL_GO, compression/PPL) is touched.

Already present before this slice: hybrid Ed25519+ML-DSA provenance
signatures for containers (`hpsi/provenance.py`, extra
`hpsi[provenance]`).

This slice adds the complementary confidentiality half in
`hpsi/sealed_artifact.py`, for a container/checkpoint byte string in
transit or at rest, addressed to a pinned recipient:

- Hybrid key establishment: ephemeral X25519 **and** ML-KEM-768
  (FIPS 203); the content key is HKDF-SHA512 over both shared
  secrets, so breaking only one component does not recover it.
- AES-256-GCM encryption with the framed sealed header (magic,
  header length, kind, algorithm, label, recipient fingerprint,
  ephemeral key, ML-KEM ciphertext, nonce) as associated data.
- Fail-closed: without `cryptography` ML-KEM support every entry
  point raises; there is no classical-only fallback. Downgraded,
  tampered, truncated, wrong-label and wrong-recipient blobs are
  rejected.
- The module is not imported by `hpsi/__init__`; the container core
  stays stdlib-only.

Honest limits: sealing proves nothing about who sealed the artifact
(anyone with the recipient public keys can seal) and is not a
substitute for a provenance signature — pair the two when both
confidentiality and authenticity are required. Sealed overhead
(header + 1088-byte ML-KEM ciphertext + GCM tag, roughly 1.9 KB measured) is
real bytes and must never be counted inside, or hidden from, any
compression measurement: unseal first, then measure the artifact
itself.

Tests: `tests/test_sealed_artifact.py` (roundtrip, overhead bounds,
tamper/truncation, downgrade, wrong recipient/label). They skip when
ML-KEM support is absent; CI already installs
`cryptography>=51,<52`, so they run there.
