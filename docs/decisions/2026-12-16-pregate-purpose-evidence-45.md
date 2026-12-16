# Pre-gate purpose evidence, round 45 (2026-12-16) — NOT a gate approval

A residual QKV absent from `raw` loaded, though the writer
already refused it. Now fail-closed on load; no format or codec
change, no criterion invented.
Base HEAD before this round: `91864e7` (local).
Round 44 was pushed this round as remote snapshot `4134d4c` over
`c1f1784` (connector approval granted; no force/merge); this
round is local on top until the next approved push.

## Fixed (real defect, reproduced before the fix)

- A v1 manifest with `layers=1`, the QKV name in `residual`, and
  no raw tensor loaded as a model; `linears_payload_bytes` then
  leaked a raw `KeyError` for the missing residual. Under v3 the
  stored-payload sum raised that `KeyError` during load itself,
  past `load_encoded`'s ValueError contract. The writer-side
  partition check already required `residual <= raw` (its comment
  claimed it mirrored load; load lacked that clause).
- The load partition check now also requires every residual name
  present in `raw`, raising the same partition ValueError. A
  residual present in raw still loads and is counted (8 bytes
  for a 2x2 fp16 control).

## Tests

One case added to `TestMalformedManifestSchema`
(`tests/test_identity_uniqueness.py`): v1/v3 residual-absent
refused; residual-in-raw control loads with payload 8. Directed
run (directory CRC + identity uniqueness + container + file-IO
hardening + CLI fuzz/positive-int/provenance + experimental
pipeline + joint code entropy): 149 tests OK, 6 skipped (ML-DSA
absent). Wider run (malformed + security audit + block access +
provenance ML-DSA + kernel limits): 81 OK, 11 skipped.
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
