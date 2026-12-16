# Pre-gate purpose evidence, round 16 (2026-12-15) — NOT a gate approval

CLI non-regular-path hangs fixed; no format or codec change, no
criterion invented. Base HEAD before this round:
`cce3c2850a894223791d7f3ab8381c016affdb79`.

## Fixed (real defects found by probing, B-07 class on CLI surfaces)

- `hpsi extract --force <container> <tensor> <fifo>` blocked in
  `open()` forever (no reader on the FIFO; confirmed by timeout).
  The reader already refused non-regular input without blocking
  (audit B-07); the CLI output side did not. `_extract` now opens
  with `O_NONBLOCK` and refuses a non-regular output by `fstat`
  before any truncation, so FIFO/device targets fail closed (rc 1,
  input byte-identical) instead of hanging. Extracting to
  `/dev/null` is therefore refused too, consistent with the
  regular-file-only reader/writer policy.
- A FIFO key file hung the same way: `verify-provenance
  --public-key <fifo>` and `sign --private-key <fifo>` (mode 0600)
  blocked in `open()` forever. `_read_key_file` now opens
  `O_NONBLOCK`, requires a regular file by `fstat`, and applies the
  private-mode check to the opened fd — which also closes the
  stat-then-open swap window for that check.
- `provenance-keygen` compared private/public paths lexically, so
  an alias such as `sub/../k.json` vs `k.json` passed the differ
  check, wrote the private key, then deleted it when the public
  write hit `O_EXCL` on the same file. Paths are now compared
  resolved, like `sign` already did, and refused before any write.

## Tests

New `CliNonRegularPathTests` in `tests/test_file_io_hardening.py`
(extract `--force`/plain onto FIFO and `/dev/null` refused, input
pinned; FIFO public/private key refused with no signed output
created, regular invalid key control; keygen resolved-alias
refused, no file left). Directed run (pre-gate evidence + directory
CRC + identity uniqueness + container + file-IO hardening + CLI
fuzz/positive-int/provenance): 115 tests OK, 6 skipped (ML-DSA
absent in this environment; provenance CLI fails closed, as
already pinned). Wider run (malformed + security audit + block
access): 64 OK.

## Limitations pinned (not waived)

A hostile local process racing path checks can still swap paths
between open and use; the fd checks close the alias/hang cases, not
a sandbox claim. `--force` onto a distinct existing regular file
still truncates it before streaming, so a corrupt payload removes
that target (pre-existing documented behaviour). Synthetic
fixtures; CRC-32 integrity, not cryptographic authenticity; raw
codec only, so no compression/performance/real-model claim.
Provenance signing itself was not exercised here (no ML-DSA in
this environment); only the pre-crypto path refusals were.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
