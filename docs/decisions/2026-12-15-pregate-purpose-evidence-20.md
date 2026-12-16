# Pre-gate purpose evidence, round 20 (2026-12-15) — NOT a gate approval

CLI `sign` now keeps its "refusing to overwrite" promise
atomically; no format or codec change, no criterion invented.
Base HEAD before this round: `fc1be30ec19906fc5b7415c6e82246e31edd0d86`.

## Fixed (real defects, reproduced before the fix)

- `sign` checked the output with `Path.exists()`, which is false
  for a dangling symlink: signing onto one silently destroyed the
  link via the writer's rename (reproduced: link gone, regular
  file in its place, rc 0 path).
- The same check-then-rename sequence could not cover a
  destination created while signing read and hashed the input:
  `write_container`'s `os.replace` would clobber it, despite the
  refusal promise (the extract round-19 class, on the sign path).
- Fix: `write_container(..., no_clobber=True)` refuses any
  existing destination node (regular/symlink incl. dangling/FIFO/
  directory) before a temp file exists and publishes with
  `os.link` instead of `os.replace`, so a destination appearing
  mid-write fails atomically and is preserved byte-identical,
  with no temp litter. `sign_container_file` passes it through;
  CLI `sign` uses `os.path.lexists` for the early refusal (before
  the key file is read) plus `no_clobber=True` at publish.
  Default writer/API behavior is unchanged (overwrite, symlink
  replaced itself, as documented).

## Tests

New `WriterNoClobberTests` in `tests/test_file_io_hardening.py`
(existing regular preserved bytes/mode, dangling symlink refused
and preserved, destination created during write refused and
preserved, new destination still works, non-bool `no_clobber`
rejected, CLI `sign` refuses dangling-symlink output before
reading the key). Directed run (pre-gate evidence + directory CRC
+ identity uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 128 tests OK, 6 skipped (ML-DSA
absent in this environment, so the crypto sign roundtrip itself
is covered only where ML-DSA exists). Wider run (malformed +
security audit + block access): 64 OK.

## Limitations pinned (not waived)

No-clobber publishing needs hardlink support in the output
directory (same limitation as extract without `--force`); if the
directory fsync fails after publish, the error propagates with
the output already in place (writer precedent). A destination
swapped in the final instant is refused by `link`, not by the
early check, so the error surfaces after signing work is done.
Synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/
real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
