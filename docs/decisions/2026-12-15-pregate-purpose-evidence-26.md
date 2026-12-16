# Pre-gate purpose evidence, round 26 (2026-12-15) — NOT a gate approval

Truthiness is not consent on security flags: non-bool values no
longer claim the reserved namespace or switch off the hybrid
provenance requirement; no format or codec change, no criterion
invented.
Base HEAD before this round: `9e11f70d4b853f229a555fea549d920c7b5b0ce5`.

## Fixed (real defects, reproduced before the fix)

- `build_container`/`write_container` accepted any truthy
  `allow_reserved_names`: `"false"` and `1` (stringly-typed config
  values) silently claimed the reserved namespace
  (`hpsi.provenance.envelope` built successfully), defeating the
  R-2a admission boundary. Both entry points now require a real
  `bool` (`TypeError`, same gate as `follow_symlinks`/`no_clobber`);
  `write_container` checks before touching the destination, and
  explicit `True`/`False` behaviour is unchanged.
- `ProvenancePolicy(require_hybrid=0/None/"")` switched the hybrid
  requirement off, so a single-algorithm allow-list constructed and
  `check("ed25519")` passed — the downgrade configured away by
  accident, exactly what the policy docstring promises cannot
  happen. `require_hybrid` must now be a real `bool`
  (`ValueError`); explicit `False` remains the only way to allow
  single-algorithm envelopes.
- `ProvenancePolicy(allowed_algorithms="ed25519+mldsa65")` iterated
  the bare string per-character (and a generator was consumed at
  construction, then rejected everything). It must now be a
  non-empty tuple/list.

## Tests

New `BoolFlagTypeConfusionTests` in `tests/test_file_io_hardening.py`
(flag matrix `"false"`/`"true"`/`1`/`0`/`0.0`/`None`/`[]` + True/False
controls, destination untouched on refusal, policy matrix +
explicit-False control, allowed-algorithms type matrix + default
control). Directed run (pre-gate evidence + directory CRC + identity
uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 151 tests OK, 6 skipped (ML-DSA
absent). Wider run (malformed + security audit + block access +
experimental pipeline + provenance ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Programmatic-API hardening only: a caller who can pass
`allow_reserved_names=True` or `require_hybrid=False` explicitly
still can — this closes accidental/stringly-typed consent, not
deliberate opt-in. Crypto-present end-to-end verification is not
exercised here (`cryptography` absent). `verify_container_file`
still CRC-streams every block first (bounded memory, unbounded time
within reader limits); `sign_container_file` still materialises all
tensors in RAM. Synthetic fixtures; CRC-32 integrity, not
cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
