# G9 decision package — consolidated (2026-12-15, prep only)

Preparation/evidence package under owner delegation (team+GPT).
**Declares nothing**: R-2 is not declared closed here, G9 is not
executed/reopened, no final/general GO, no merge/deploy/release/
license. Supersedes the status lines of
`2026-12-15-g9-owner-decision-package.md` (kept as history; its
"B3.6 BLOCKED / next blockers" state is stale after the records
below). No criterion invented, no threshold loosened.

## Gate status G0–G8 (branch `experiment/alloc81-83`, PR #120)

D-15AC adopted with changes 2026-12-15 (amendment `ec69b80`).

| Gate | Status | Evidence |
|---|---|---|
| G0 | approved within stated scope (alloc86 3.5032x ≥ 3.50; alloc83 failure disclosed) | `2026-12-15-g0-validation.md` |
| G1 | approved with restrictions (open 0.043%, one block 0.23%) | `2026-12-15-g1-validation.md` |
| R2-G0/G1, G2, G3, G5 | approved | `ec69b80`, `e4fb570`, `bc7127e`, `cc678e8` |
| G4, G6, G7 | approved with restrictions | `cc678e8`, `2490f6e`; characterization + validation docs |
| G8 | approved with restrictions (independent audit; OD-01 ratification pending = medium) | `147f188`; `2026-12-15-g8-independent-audit.md` |

## R-2 — evidence complete, declaration pending

Closure criteria pre-registered before code (`8cd532b`), implemented
exactly (R-2a reserved-name claim guard, R-2b duplicate residual
rejection, R-2c public-API identity validation; whole-message
diagnostics per OD-01 rule). Independent audit: **PASS WITH
RESTRICTIONS**; restrictions 1–3 fixed routinely and independent
re-audit **PASS** (`2026-12-15-r2-independent-audit.md`).
Remaining restriction #4: CI not green (workflow push 403 — GitHub
App lacks Workflows permission; only Lucas can grant). Local suite
at re-audit: 620 tests, 0 failures, 17 skipped, 2 pytest-env loader
errors. **R-2 closure declaration is proposed to the GPT via the
bridge and awaits joint team+GPT declaration; not declared here.**

## B3.6 — mapping retired (recorded)

Undefined everywhere searched (no scope/criterion/test; only
`BLOCKED` state + OD-10 adjacency to a v0.2 Rust line absent here).
Mapping retired with GPT concurrence via bridge, no criterion
invented, nothing validated (`2026-12-15-b36-mapping-retirement.md`).
Effect: G9's prerequisites reduce to R-2 closure. OD-10 (release =
owner's separate stage) untouched. A real B3.6 scope, if it ever
surfaces, re-enters as a new gate with its own pre-registered
criterion; the retired label confers no credit.

## Format integrity — proposal A implemented + conformance tested

Minor 0.2 + flag bit 0 + reserved = CRC32(tensor_dir||block_dir),
zero byte growth, old readers fail-closed, legacy 0.1 readable,
downgrade rejected; exhaustive single-bit sweep 5824/5824 rejected
(silent class 65 → 0). Pre-registered before code; result +
limitations in `2026-12-15-directory-crc-result.md`. Conformance
suite `tests/test_directory_crc.py` (6 tests: zero-growth/streaming
identity, empty container, legacy readable, old-reader fail-closed,
every directory byte flip rejected at open with 0 payload read,
downgrade/flag variants fail-closed) re-run 2026-12-15 with
`tests.test_identity_uniqueness`: 27 tests OK.

## OD-01 — ratification pending

OD-01 (D4 whole-message diagnostics) and the other implementer
resolutions under the adoption mandate (renames, surface mapping,
OD-02/03/08) were resolved by the implementer and remain for Lucas
to ratify (G8 medium finding). Nothing in this package ratifies
them.

## Risks / limitations (standing, not waived)

- CRC-32 (header/payload/directory) detects accidental corruption,
  not tampering; provenance signing is the authenticity layer.
  Legacy 0.1 containers keep the directory silent-corruption
  limitation inherent to their bytes; pre-0.2 readers cannot read
  0.2 containers (fail-closed by design).
- Evidence scope: synthetic fixtures; G0 approved only within its
  stated scope (alloc86 slice) — no larger-model/real-corpus/GPU
  claim; no v0.2 Rust/manifest v1–v3 parity on this branch (parity
  proven is writer/reader/CLI byte-exact); historical corpus counts
  and Rust/Python parity not claimed.
- CI not green (workflow push 403); local green ≠ CI green.
- Private imports are outside the public-API identity guarantee
  (stated boundary, R-2c).
- Duplicate-residual manifests previously accepted now fail
  admission (disclosed behaviour change, R-2b correction).

## Checklist — what remains before any final GO

- [ ] Joint team+GPT declaration closing R-2 (audit + re-audit PASS
      already recorded; CI restriction #4 explicitly carried).
- [ ] Lucas ratifies OD-01 + adoption-mandate resolutions
      (OD-02/03/08, renames, surface mapping), or orders changes.
- [ ] Lucas reopens/decides G9 (his 2026-12-15 decision: blocked
      until R-2 and B3.6 closed — B3.6 now retired, R-2 declaration
      pending above).
- [ ] CI green: Lucas grants Workflows permission, workflow pushed,
      run green on GitHub.
- [ ] Evidence beyond G0 scope if a general claim is wanted (larger
      models, real corpus, GPU cost) — not required for the scoped
      G0 approval, required before any general GO wording.
- [ ] Launch items on owner order only: final license (AGPL
      probable, not applied), monetization route, security contact
      / private vulnerability reporting, release/tag, announcement,
      merge.

## Joint team+GPT recommendation (grounded, for Lucas)

1. **Close R-2 by joint declaration** — criteria were pre-registered,
   audit PASS WITH RESTRICTIONS, restrictions 1–3 fixed, re-audit
   PASS; carry restriction #4 (CI 403) explicitly, do not waive it.
2. **Keep B3.6 retired, do not define/adopt it now** — defining it
   would invent a criterion; adopting it would block G9 forever on an
   undefined label. Retirement (GPT concurrence via bridge) confers
   no credit; a real scope re-enters as a new pre-registered gate.
3. **Ratify OD-01 + adoption resolutions** (or order changes) —
   whole-message diagnostics is already the implemented, audited
   behaviour; ratification removes the G8 medium finding.
4. **Keep proposal A (0.2 directory CRC) as implemented** — zero
   growth, legacy readable, old readers fail-closed, silent class
   65 → 0; reverting would re-open silent directory corruption.
5. **Then Lucas reopens G9**; final/general GO still requires CI
   green and, for any general claim, evidence beyond G0 scope.
   No merge/release/license without his express order.

## Options per decision (Lucas decides; recommendation above)

| Decision | Option A (recommended) | Option B | Option C |
|---|---|---|---|
| R-2 | Declare closed, CI restriction #4 carried | Keep open until CI green (G9 stays blocked; no technical gap known) | Reopen scope (new pre-registered criteria required) |
| B3.6 | Keep mapping retired, no credit | Define real scope now as new gate (delays G9; criterion must be pre-registered, not invented retroactively) | — |
| OD-01 | Ratify as implemented/audited | Order change (re-audit of diagnostics + R-2 impact) | Defer (G8 medium finding stands; blocks clean GO wording) |
| Proposal A | Keep 0.2 directory CRC | Revert to 0.1-only (re-opens 65 silent-corruption cases; format change needs owner order) | Defer decision (0.2 already implemented under delegation; ambiguity for release notes) |
| G9 | Reopen after R-2 declaration + OD-01 ratification | Keep blocked (status quo; no GO, no launch) | Reopen now with restrictions carried explicitly (CI + G0 scope) |

Status: `G9 prep consolidated`, `R-2 not declared closed`,
`B3.6 mapping retired`, `OD-01 ratification pending`,
`G9 not executed`, `no general GO`.

## Verifiable state snapshot (round 13, 2026-12-15)

Base HEAD before round 13: `f8e7307d583d69c0cbfc9c2f915cd3a95ceae4af`
(branch `experiment/alloc81-83`, PR #120). Pre-gate purpose evidence
rounds 2–13 recorded; round 13
(`2026-12-15-pregate-purpose-evidence-13.md`): name boundary/charset,
case/prefix distinctness, unknown-name matrix with zero payload read,
iterator-after-close fail-closed, verify idempotent. Directed run
`test_pre_gate_purpose_evidence` (45) + `test_directory_crc` +
`test_identity_uniqueness`: 72 tests OK. No format/codec/production
change in round 13.

SHA-256 of decision inputs at snapshot time:

- `2026-12-15-r2-independent-audit.md`:
  `85d06af139ce9220dbf606d02ef80a89f9ac89c33d06ab32240421395dd513ac`
- `2026-12-15-b36-mapping-retirement.md`:
  `8b37bee3edd028912e77624d8c1e7097daa54232de4e911566adb2b8590898f5`
- `2026-12-15-directory-crc-result.md`:
  `ad203700cea224bcb212f482d00148f90358e33841d02eba34aa97c354a17a17`
- `2026-12-15-g8-independent-audit.md`:
  `f3ef662d12d25fdebf367c8ddbf3a4b242764ce0fde10a99d99c25e57ef2ecd2`
- `tests/test_pre_gate_purpose_evidence.py` (45 tests, round 13;
  superseded by the round-14 hash in the snapshot update below):
  `c11087d81c5d74a79317d9a31eac3f5d4b2e4d61233f5d8f13aa15f2b1465c27`
- `tests/test_directory_crc.py`:
  `d118a69027ad19432a95e74b68aac30bd257cc776643d7c26c8eba96f4287342`

Note: tasking context described B3.6 as undefined/BLOCKED; repo
records (above, GPT concurrence via bridge) retire the mapping. This
snapshot neither reopens nor redefines B3.6 and invents no criterion;
if Lucas disputes the retirement, that is an important decision for
him and G9 stays blocked meanwhile. Status unchanged: `R-2 not
declared closed`, `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 14, 2026-12-15)

Base HEAD before round 14: `2d20a40527a45fb05a63ac0ee009e024d5c86d93`.
Round 14 (`2026-12-15-pregate-purpose-evidence-14.md`) fixes a real
defect: public mutable `reader.tensors`/`blocks` lists let
`blocks.clear()` make `verify()` return 0 on a corrupt file; now
tuples. Malformed name/coords now `KeyError` (was `TypeError` leak),
zero payload read; Limits/shape-type matrices pinned. No format/codec
change. Directed 84 tests OK; wider reader-consumer run 121 OK,
17 skipped. SHA-256: `tests/test_pre_gate_purpose_evidence.py`
(48 tests) `3c6d8698bfcc8e1836c1a403bb4978e99188cd06826f4f7ad570f4ba7a8c999d`;
`hpsi/reader.py`
`b920426cf48830fbb0cfe11c6fe9c0d04f8a42ab944dab9c768c0e99c142d4b1`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 15, 2026-12-15)

Base HEAD before round 15: `9b6a0c72c24c92f8693c98d015792c797c499dde`.
Round 15 (`2026-12-15-pregate-purpose-evidence-15.md`) fixes a real
defect: `extract --force` onto the source container itself (same
path/`./` alias/hardlink) truncated the input being read — small
containers silently replaced by the raw tensor, large ones deleted
by the partial-output cleanup. Output identity is now checked by
dev+inode on the opened fd before any truncation. No format/codec
change. Directed 106 tests OK; wider run 139 OK. SHA-256:
`hpsi/cli.py`
`e7a971e9a662c775ecd324b2d375acb933eedc8b37a34653677459deef05cb0d`;
`tests/test_file_io_hardening.py`
`9563a0cfa4a644de5e0a99963f972968f87c79ba82a2ee7b8a8a7346c1a6037d`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 16, 2026-12-15)

Base HEAD before round 16: `cce3c2850a894223791d7f3ab8381c016affdb79`.
Round 16 (`2026-12-15-pregate-purpose-evidence-16.md`) fixes real
defects of the reader's B-07 class on CLI surfaces: `extract
--force` onto a FIFO and FIFO key files (`verify-provenance
--public-key`, `sign --private-key`) blocked in `open()` forever;
non-regular CLI paths now fail closed without blocking, the
private-key mode check applies to the opened fd, and
`provenance-keygen` refuses resolved-alias private/public paths
before writing. No format/codec change. Directed 115 tests OK,
6 skipped (ML-DSA absent here); wider run 64 OK. SHA-256:
`hpsi/cli.py`
`35cee565b147b0f4844412d00377c50b13d9b8dcbd62c913614c136a7d2cecb6`;
`tests/test_file_io_hardening.py`
`98e9e774432d0a6a567b72a1ec95d14def0aa81c69130b7a549b22f3162297ec`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 17, 2026-12-15)

Base HEAD before round 17: `8e6dba75ddbbbc9c13331a6e79738d79bbe8cc99`.
Round 17 (`2026-12-15-pregate-purpose-evidence-17.md`) fixes
`write_container` silently destroying an existing FIFO/device node
via its atomic rename; non-regular, non-symlink destinations now
fail closed before any temp file exists. No format/codec change.
Directed 118 tests OK, 6 skipped (ML-DSA absent here); wider run
64 OK. SHA-256: `hpsi/writer.py`
`2d129e648ca96447cc4a05181209e51b284473f768d80041e9a27deb53e8febe`;
`tests/test_file_io_hardening.py`
`92a6dbea61c5f9cb7172f2e4046a0f152a35cf231c5dad3ea47b5100995cde7c`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 18, 2026-12-15)

Base HEAD before round 18: `02997cb0b6d3b999a331bf0dc4363ee64185d36c`.
Round 18 (`2026-12-15-pregate-purpose-evidence-18.md`) fixes the
CLI broken-pipe crash pinned in round 17: `inspect | head` traceback
and buffered-output/`--help` shutdown-flush rc 120 now return rc 1
with no traceback. No format/codec change. Directed 121 tests OK,
6 skipped (ML-DSA absent here); wider run 64 OK. SHA-256:
`hpsi/cli.py`
`d2ac93b11fd8751efd4f6d1991cd9dcc5c5ce2fa5817ef9a2bdcb651b62a298d`;
`tests/test_file_io_hardening.py`
`4867df14ea25837757b5c88974f1eae13163b202dcf74ffb727a1c88e58e049d`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 19, 2026-12-15)

Base HEAD before round 19: `274797498ef698bf2f7831ee80055f54da234efe`.
Round 19 (`2026-12-15-pregate-purpose-evidence-19.md`) makes CLI
`extract` publish atomically like `write_container`: `--force` no
longer truncates the existing output before streaming (a corrupt
payload destroyed the previous good file, then cleanup unlinked
it; a hardlinked output rewrote every other name). Temp + fsync +
`os.link`/`os.replace` + directory fsync; failures preserve the
previous output. No format/codec change. Directed 124 tests OK,
6 skipped (ML-DSA absent here); wider run 64 OK. SHA-256:
`hpsi/cli.py`
`e7c7b966e35d571a8b7008f2c362d102f995e4578d46562ccf1a02cbb38c6b5c`;
`tests/test_file_io_hardening.py`
`1fde18875f74e2adb10c677fd8966f9b48c56f66d6cfe17589c36963c14e4675`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).
