# Pre-gate purpose evidence, round 19 (2026-12-15) — NOT a gate approval

CLI `extract` now publishes atomically, mirroring `write_container`;
no format or codec change, no criterion invented. Base HEAD before
this round: `274797498ef698bf2f7831ee80055f54da234efe`.

## Fixed (real defects, reproduced before the fix)

- `extract --force` truncated the existing output before streaming,
  so a corrupt payload (CRC failure mid-stream) destroyed the
  previous good file and the partial-output cleanup then unlinked
  it: rc 1 and the old output gone. A crash mid-extract likewise
  left a partial file at the destination.
- `extract --force` onto a hardlinked output silently rewrote every
  other name of the inode, unlike the writer's rename.
- Fix: stream to a temp file in the output directory (mode per the
  writer B-06 policy: existing regular output keeps its bits, new
  file `0o666 & ~umask`), fsync, then publish — `os.link` without
  `--force` (atomic no-clobber) or `os.replace` with it — plus
  parent-directory fsync. Any failure leaves the previous output
  and its other hardlinks byte-identical, with no partial file or
  temp litter. Existing non-regular outputs (symlink/FIFO/device/
  directory) and output-is-input (path/alias/hardlink) are still
  refused before any temp exists; an output created or edited
  while the tensor streams is refused at publish, not clobbered.

## Tests

New `CliExtractAtomicTests` in `tests/test_file_io_hardening.py`
(corrupt `--force` preserves previous bytes/mode, no litter;
successful `--force` preserves other hardlinks and mode; output
created/edited mid-stream refused, content preserved). Directed
run (pre-gate evidence + directory CRC + identity uniqueness +
container + file-IO hardening + CLI fuzz/positive-int/provenance):
124 tests OK, 6 skipped (ML-DSA absent in this environment).
Wider run (malformed + security audit + block access): 64 OK.

## Limitations pinned (not waived)

Publishing by rename/link changes the output inode on `--force`
(ownership/ACLs/xattrs of the old file are not carried over, only
mode bits), needs write access to the output directory even when
the existing file alone was writable, needs free space for old +
new output to coexist, and no-clobber publishing needs hardlink
support in that directory; a destination swapped for a non-regular
node in the final instant before publish is the same TOCTOU window
`write_container` already has. If the directory fsync fails after
publish, rc is 1 with the output already in place (writer
precedent). Synthetic fixtures; CRC-32 integrity, not
cryptographic authenticity; raw codec only, so no
compression/performance/real-model claim.

Approves no gate: R-2 not declared closed, B3.6 mapping retired in
repo records with GPT concurrence (no credit, no criterion invented;
not redefined here), OD-01 ratification pending, G9 not
executed/reopened, no final/general GO. CI not green (workflow push
403; local green ≠ CI green). G9 decision package:
`2026-12-15-g9-decision-package-consolidated.md`.
