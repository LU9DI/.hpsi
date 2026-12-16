# Pre-gate purpose evidence, round 22 (2026-12-15) — NOT a gate approval

Hostile JSON nesting no longer crashes verification or the CLI with
a traceback; no format or codec change, no criterion invented.
Base HEAD before this round: `ed283c01d492d1d8884d3cbb74442d1ba14ed7e2`.

## Fixed (real defect, reproduced before the fix)

- Size caps do not bound nesting depth. A 400 KiB envelope of
  `[[[[...]]]]` sits inside round 21's 1 MiB envelope cap, and
  60 KiB inside the 64 KiB key-file cap, yet both recurse past the
  interpreter limit in `json.loads`. `RecursionError` is not a
  `ValueError`, so it escaped every caller's error handling:
  `verify_container_reader` raised it raw instead of
  `ProvenanceError`, and `verify-provenance` with a hostile key
  file died with a traceback instead of `error: ...` + rc 1
  (both reproduced end-to-end before the fix). The experimental
  manifest parse shared the same unguarded `strict_json_loads`.
- Signing had the mirror gap on the encode side: claims nested
  ~50k deep raised raw `RecursionError` from the round-21 claims
  size check (which caught only `TypeError`/`ValueError`), and
  `sign_manifest`'s round-trip check likewise.
- Fix: `identity.strict_json_loads` converts `RecursionError`
  (parse or surrogate scan) to `IdentityError` with a whole
  message, same class as duplicate keys / lone surrogates, so
  existing callers refuse cleanly (envelope → `ProvenanceError`,
  key file → CLI rc 1, experimental manifest → `ValueError`).
  `sign_container_tensors` refuses too-deep claims before
  hashing/crypto; `sign_manifest` treats them as non-JSON data.
  No depth limit is imposed by policy: whatever the interpreter
  can parse/encode still works (100-deep control parses).

## Tests

New `DeepJsonNestingTests` in `tests/test_file_io_hardening.py`
(strict loads refusal + 100-deep boundary control, deep envelope
inside the cap → `ProvenanceError`, CLI deep key file → rc 1,
deep claims refused before crypto). Directed run (pre-gate
evidence + directory CRC + identity uniqueness + container +
file-IO hardening + CLI fuzz/positive-int/provenance): 135 tests
OK, 6 skipped (ML-DSA absent in this environment). Wider run
(malformed + security audit + block access + experimental
pipeline + provenance ML-DSA): 82 OK, 11 skipped.

## Limitations pinned (not waived)

The refusal threshold is the interpreter recursion limit, not a
format rule: nesting just under it still parses (bounded by the
existing size caps). `verify_envelope` on a programmatically
built deep manifest (unreachable via parse now) can still raise
`RecursionError` from canonical encoding when crypto is present.
`verify_container_file` still CRC-streams every block first
(bounded memory, unbounded time within reader limits);
`sign_container_file` still materialises all tensors in RAM.
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
