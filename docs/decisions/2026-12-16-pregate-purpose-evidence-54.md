# Pre-gate purpose evidence, round 54 (2026-12-16) — NOT a gate approval

Dict-subclass views of `reps`/`embed_reps`/`raw` diverged between
validation and writing. `write_encoded` now snapshots plain dicts
(and the residual sequence) once; no format or codec change, no
criterion invented.
Base HEAD before this round: `66f1e01` (local).
Rounds 46-53 push was attempted once via the connector snapshot;
the approval card expired (`approval_expired`, action not
performed) and it was not retried. Rounds 46-54 are local on top
of remote `402170d` until the next approved push.

## Fixed (real defect, reproduced before the fix)

- Validation reads the sections via keys/values, the manifest and
  tensor loops via `items()`, and the entropy paths via
  `__getitem__`. A dict subclass overriding one view wrote
  different values than the model held and validation saw,
  silently: held scale 1.0 written as 7.0 (`items()` override),
  held raw 1.0 written as 7.0, held codes 0 entropy-streamed as
  codes 1 (`__getitem__` override).
- Pre-registered criterion: write/load returns the held values
  on the plain, entropy and raw paths; unmutated control
  unchanged.
- Fix: `write_encoded` snapshots `dict(reps/embed_reps/raw)`
  (copying a subclass's underlying storage, ignoring overridden
  views) plus the residual sequence into a plain `EncodedModel`
  before validation, so validation, manifest and tensors all
  describe the same model; non-`EncodedModel`/non-dict sections
  refuse with `ValueError`. Provenance overhead is still
  reported on the caller's model. Encoded bytes for an unchanged
  model are identical; no format/codec change.

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): lying `items()`/`__getitem__`
dict subclasses on reps (plain + entropy) and raw; write/load
returns the held values. Before the fix the same constructions
loaded back 7.0 / codes 1 (reproduced).
Directed run (directory CRC + identity uniqueness + container
+ file-IO hardening + CLI fuzz/positive-int/provenance +
experimental pipeline + joint code entropy): 158 tests OK,
6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + provenance ML-DSA + kernel limits):
81 OK, 11 skipped.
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
