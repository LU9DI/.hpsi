# Pre-gate purpose evidence, round 15 (2026-12-15) — NOT a gate approval

CLI extract in-place destruction fix; no format or codec change, no
criterion invented. Base HEAD before this round:
`9b6a0c72c24c92f8693c98d015792c797c499dde`.

## Fixed (real defect found by probing)

- `hpsi extract --force <container> <tensor> <container>` truncated
  the input before streaming blocks from it: small containers were
  silently replaced by the raw tensor (rc 0, container destroyed),
  large ones (300_000-byte tensor, block_size 64) failed mid-stream
  and the partial-output cleanup then unlinked the container
  (rc 1, input deleted). Hardlink aliases of the input had the same
  effect; `sign` already refused in-place output, `extract` did not.
- `_extract` now takes the source path, opens the output without
  `O_TRUNC`, compares dev+inode of the opened fd against the source
  (same path, `./` alias and hardlink all count), and only then
  ftruncates under `--force`. Refusal leaves the input byte-identical
  and never unlinks it. Distinct `--force` targets and the existing
  symlink-output refusal are unchanged.

## Tests

New `test_extract_refuses_output_that_is_the_input` in
`tests/test_file_io_hardening.py` (same path, `./` alias, no-force,
hardlink, distinct-target control; input bytes pinned throughout).
Directed run (pre-gate evidence + directory CRC + identity
uniqueness + container + file-IO hardening + CLI fuzz/positive-int):
106 tests OK. Wider run adding malformed + security audit: 139 OK.

## Limitations pinned (not waived)

A hostile local process racing the check could still swap paths
between open and truncate; the fd dev+inode comparison closes the
alias cases, not a sandbox claim. `--force` onto a distinct existing
file still truncates it before streaming, so a corrupt payload
removes that target (pre-existing documented behaviour). Synthetic
fixtures; CRC-32 integrity, not cryptographic authenticity; raw
codec only, so no compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
