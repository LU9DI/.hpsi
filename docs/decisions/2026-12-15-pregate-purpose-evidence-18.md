# Pre-gate purpose evidence, round 18 (2026-12-15) — NOT a gate approval

CLI broken-pipe crash fixed (limitation pinned in round 17); no
format or codec change, no criterion invented. Base HEAD before this
round: `02997cb0b6d3b999a331bf0dc4363ee64185d36c`.

## Fixed (real defect, reproduced before the fix)

- `hpsi inspect <many-tensor container> | head -1` died with a
  `BrokenPipeError` traceback; small outputs buffered until
  interpreter shutdown failed the final flush with rc 120 (also
  `--help`, where argparse prints then raises `SystemExit` before
  any flush). `cli.main` now wraps the implementation: explicit
  stdout flush inside the guard, `BrokenPipeError` (stdout or
  stderr, including the argparse `SystemExit` path) redirects both
  streams to devnull so the shutdown flush cannot re-raise, and
  returns 1 like every other CLI error. Normal output, exit codes
  and `--help` behaviour are unchanged when the pipe stays open.

## Tests

New `CliBrokenPipeTests` in `tests/test_file_io_hardening.py`
(subprocess with a pre-closed pipe: small `verify`, large
`inspect`/`inspect --json`, `--help`, error path with closed
stderr — all rc 1, no traceback; normal-output control rc 0).
Directed run (pre-gate evidence + directory CRC + identity
uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 121 tests OK, 6 skipped (ML-DSA
absent in this environment). Wider run (malformed + security audit
+ block access): 64 OK.

## Limitations pinned (not waived)

A command whose work already completed (e.g. `extract` wrote and
fsynced its output) still returns 1 if its final `OK:` print hits
the closed pipe — the consumer cannot be told otherwise. If an
embedding process restores `SIGPIPE` to `SIG_DFL`, the process dies
by signal before Python raises; that is the embedder's policy, not
changed here. Synthetic fixtures; CRC-32 integrity, not
cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
