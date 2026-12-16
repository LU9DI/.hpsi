# Pre-gate purpose evidence, round 27 (2026-12-15) — NOT a gate approval

A constructed provenance policy could be rewritten by alias, and a
non-policy object could stand in for one: both now fail closed; no
format or codec change, no criterion invented.
Base HEAD before this round: `fc8c68a0c7fdd2993364ac4d0471237d971420de`.

## Fixed (real defects, reproduced before the fix)

- `ProvenancePolicy(allowed_algorithms=["ed25519+mldsa65"])` kept the
  caller's list aliased inside the frozen dataclass (frozen blocks
  rebinding, not mutation). Mutating that list afterwards rewrote
  the exact allow-list: swapping in `ed25519+mldsa44` made the
  weaker hybrid pass `check()` while the configured algorithm was
  rejected — a downgrade configured after construction, defeating
  the round-26 validation. The list is now copied to a tuple in
  `__post_init__` (which also makes list-built policies hashable).
- `verify_envelope`/`verify_container_reader`/`verify_container_file`
  accepted any non-None `policy`: a duck-typed object with a
  permissive `check()` bypassed allow-list and hybrid rules
  entirely, and `policy=False`/`"strict"` leaked `AttributeError`
  instead of failing closed. All three now require a real
  `ProvenancePolicy` (or `None` for the default), checked before
  crypto loading / file opening, mirroring the `Limits` isinstance
  gate in reader/writer. This also covers
  `experimental_pipeline.load_encoded(provenance_policy=...)`.
- `sign_container_tensors(claims=[])`/`0`/`False`/`""` silently
  dropped the claims via `claims or {}` (signer believes claims
  were signed; envelope carries `{}`), and `claims="x"` signed a
  non-object claims field. Claims must now be a dict or `None`
  (`ProvenanceError` before hashing/crypto); the manifest builder
  preserves exact claims on the verify path.

## Tests

New `ProvenancePolicyIntegrityTests` in
`tests/test_file_io_hardening.py` (alias-mutation matrix with
weaker-hybrid rejection + configured-algorithm control + hashability,
non-policy matrix `False`/`True`/`"strict"`/`0`/duck-typed across
envelope and file entry points + `None` control, claims matrix +
`None`/`{}` controls). Directed run (directory CRC + identity
uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 106 tests OK, 6 skipped (ML-DSA
absent). Wider run (malformed + security audit + block access +
experimental pipeline + provenance ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only: a caller who can construct
`ProvenancePolicy(allowed_algorithms=("ed25519+mldsa44",))` or pass
`require_hybrid=False` explicitly still can — this closes
post-construction alias rewriting and duck-typed substitution, not
deliberate configuration; a `ProvenancePolicy` subclass overriding
`check()` is still accepted (isinstance, same stance as `Limits`).
Crypto-present end-to-end verification is not exercised here
(`cryptography` absent). `verify_container_file` still CRC-streams
every block first (bounded memory, unbounded time within reader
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
