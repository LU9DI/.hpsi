# Pre-gate purpose evidence, round 25 (2026-12-15) — NOT a gate approval

Type confusion via Python's type-blind equality (`True == 1 ==
1.0`) is no longer accepted on the provenance path, and a repeated
CLI `--claim` no longer silently drops a signed claim; no format
or codec change, no criterion invented.
Base HEAD before this round: `3ac5bc8f7eea5461301fb1993cd51a15bce73e94`.

## Fixed (real defects, reproduced before the fix)

- Envelope and key-file version gates used `version != 1`, so
  `"version": true` and `"version": 1.0` passed as version 1 in
  `verify_envelope` and `_load_key_file`. Both now require
  `type(version) is int` and `version == 1`; valid files (the
  signer/exporter only ever emit int 1) are unaffected.
- `verify_container_reader` matched the signed manifest against
  the recomputed one with `==`, which is type-blind: a signed
  manifest carrying `"tensor_count": true` or `"major": 1.0`
  matched the recomputed ints. The match is now canonical-bytes
  equality (`_canonical_json(manifest) != _canonical_json(expected)`),
  strictly stronger; claims are copied from the manifest itself,
  so no legitimately signed envelope changes outcome.
- CLI `sign --claim a=1 --claim a=2` silently kept only the last
  value, dropping the first signed claim (last-wins, the exact
  failure mode `strict_json_loads` refuses for duplicate keys).
  A duplicate `--claim` key now errors rc 1 before any key read
  or output creation.

## Tests

New `TypeConfusionTests` in `tests/test_file_io_hardening.py`
(key-file/envelope version matrix true/1.0/"1" + int-1 control,
type-confused manifest refused with exact-manifest control,
duplicate `--claim` rc 1 + no output). Directed run (pre-gate
evidence + directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 147 tests
OK, 6 skipped (ML-DSA absent). Wider run (malformed + security
audit + block access + experimental pipeline + provenance
ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

Crypto-present end-to-end verification is not exercised here
(`cryptography` absent); the manifest-match test stubs
`verify_envelope` to isolate the comparison. A type-confused
manifest still needs a pinned signer's signature to reach the
match — this closes verifier strictness/cross-implementation
divergence, not an unauthenticated bypass. `verify_container_file`
still CRC-streams every block first (bounded memory, unbounded
time within reader limits); `sign_container_file` still
materialises all tensors in RAM. Synthetic fixtures; CRC-32
integrity, not cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
