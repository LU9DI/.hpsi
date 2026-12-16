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

## Snapshot update (round 20, 2026-12-15)

Base HEAD before round 20: `fc1be30ec19906fc5b7415c6e82246e31edd0d86`.
Round 20 (`2026-12-15-pregate-purpose-evidence-20.md`) makes CLI
`sign` keep its refusing-to-overwrite promise atomically: the
`Path.exists()` check missed a dangling symlink (rename destroyed
the link) and could not cover a destination created while signing;
`write_container(no_clobber=True)` refuses any existing node and
publishes via `os.link`. No format/codec change. Directed 128
tests OK, 6 skipped (ML-DSA absent here); wider run 64 OK.
SHA-256: `hpsi/writer.py`
`42f04d2fef28955b271f514980eb4014848d8713f9c7f321d94934e1559a4efc`;
`hpsi/cli.py`
`8a5833124dc775f20c3441455b31359cf3e65a45a2e1d8ec79b1286a7bd9011c`;
`hpsi/provenance.py`
`9273d11bf4de43fa8262fbe417d9f53467c44530236ddd5feb84dbc662657ae4`;
`tests/test_file_io_hardening.py`
`edd81642776dd3548de974bb0b3a4f6cf1f43fa55b68dab0bf32a55fd0eb52a9`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 21, 2026-12-15)

Base HEAD before round 21: `2078a0b87252dd20a155330eed4229991715ba44`.
Round 21 (`2026-12-15-pregate-purpose-evidence-21.md`) caps the
provenance envelope at 1 MiB: verification refused nothing before
materialising the envelope tensor (reader limits allow 8 GiB) ahead
of any signature check, and signing accepted unbounded claims.
Verify now refuses by descriptor size before reading; sign refuses
oversized claims/envelope. No format/codec change. Directed 131
tests OK, 6 skipped (ML-DSA absent here); wider run 64 OK.
SHA-256: `hpsi/provenance.py`
`6329ba0d51d47a3ab78b771275cbe8c5f2ec078d77cb8b9fb5c0ddcff07ccbbe`;
`tests/test_file_io_hardening.py`
`174063f6142a7b803b8ec1bcf6e4fb48246adb013f0bda709a45413e02eb2df7`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 22, 2026-12-15)

Base HEAD before round 22: `ed283c01d492d1d8884d3cbb74442d1ba14ed7e2`.
Round 22 (`2026-12-15-pregate-purpose-evidence-22.md`) closes the
JSON-nesting crash: size caps (1 MiB envelope, 64 KiB key file) do
not bound depth, and `RecursionError` escaped verify/CLI error
handling as a traceback; deep sign claims had the mirror encode
gap. `strict_json_loads` now fails closed with `IdentityError`;
sign refuses too-deep claims before crypto. No format/codec
change. Directed 135 tests OK, 6 skipped (ML-DSA absent here);
wider run 82 OK, 11 skipped.
SHA-256: `hpsi/identity.py` `9251ccd8ee40cce3175778e2844a450f29424d65a8ca7122ebcbb449f601f7c3`;
`hpsi/provenance.py` `6947251ae098eefcca7efc58335a4e1214fb5e91b16520cda02994767e34fa37`;
`tests/test_file_io_hardening.py` `41ba67ee62131f693c03cad9e993e0b93dfff8a22e14680bd311878b711d6c21`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 23, 2026-12-15)

Base HEAD before round 23: `63238e14efd9355f2be0cf6f80e650181c8a4b58`.
Round 23 (`2026-12-15-pregate-purpose-evidence-23.md`) closes
hostile-envelope field-type crashes: an unhashable parsed
`key_fingerprint` (`[]`/`{}`) raised raw `TypeError` in the
pinned-key lookup (CLI traceback in crypto-present environments),
and a programmatically built deep/non-JSON manifest leaked
`RecursionError`/`TypeError` from canonical encoding in
`verify_envelope`/`envelope_tensor_bytes` (round 22's pinned
limitation). All now refuse with `ProvenanceError`. No
format/codec change. Directed 138 tests OK, 6 skipped (ML-DSA
absent here); wider run 82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`9561b50d9cc01e25504d8e56825f8523558d98d0208d71dbb6ffec01e078f5cc`;
`tests/test_file_io_hardening.py`
`98867d1ba52d7395ada1de4ebe4aac1e9be14ace96f6a5c60dc7231b3a17824e`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 24, 2026-12-15)

Base HEAD before round 24: `185c2aa1e68bd8bc3bd021fb1d58aa2231476a18`.
Round 24 (`2026-12-15-pregate-purpose-evidence-24.md`) closes the
non-finite-JSON gap: `strict_json_loads` accepted the non-JSON
tokens NaN/Infinity/-Infinity and overflow literals (1e999 -> inf)
in envelope/key-file/experimental-manifest parsing, and canonical
encoding emitted them back, so sign accepted NaN claims into an
envelope that could never verify (NaN != NaN manifest match).
Parse now refuses non-finite numbers with `IdentityError`;
`_canonical_json` uses `allow_nan=False` and sign refuses
non-finite claims before crypto. No format/codec change.
Directed 143 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/identity.py`
`57accacd1da06c4641d514ca45c316952a305568a95b460c9e7e6c14353c4d1e`;
`hpsi/provenance.py`
`dc4a17c86a48c9da3eb7eebb6c250e4b611b852ad8798d8ec5848dc857b24db5`;
`tests/test_file_io_hardening.py`
`45ee7d15edfd553dfcb4dfecef459f54929ceedef57cedabfea8c120e6ba0bcb`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 25, 2026-12-15)

Base HEAD before round 25: `3ac5bc8f7eea5461301fb1993cd51a15bce73e94`
(round 24 pushed as snapshot `eeda7463a7d854f5d84d562702b510205b999ec0`
over `f4b4863`). Round 25
(`2026-12-15-pregate-purpose-evidence-25.md`) closes type
confusion via Python's type-blind equality (True == 1 == 1.0):
envelope/key-file `"version": true`/`1.0` passed the `!= 1` gate,
and a signed manifest with `"tensor_count": true`/`"major": 1.0`
matched the recomputed ints under `==`. Version gates now require
`type(version) is int`; the manifest match is canonical-bytes
equality. A repeated CLI `--claim` key (silent last-wins, first
signed claim dropped) now errors rc 1. No format/codec change.
Directed 147 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/cli.py`
`10c250269fc043e75843a907c199f8e4abef10adf68597c7e9aa11b654d4e880`;
`hpsi/provenance.py`
`caf01d233e46f68a26f59ab240eaffa1231a6731a006ceb22ef3bc33f80326c6`;
`tests/test_file_io_hardening.py`
`9b885e35d7702e7cd04c6db0a914fd34e00a6a7e8f32b1b214ff916cce39309b`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 26, 2026-12-15)

Base HEAD before round 26: `9e11f70d4b853f229a555fea549d920c7b5b0ce5`.
Round 26 (`2026-12-15-pregate-purpose-evidence-26.md`) closes
truthiness-as-consent on security flags: `allow_reserved_names=
"false"`/`1` silently claimed the reserved namespace (R-2a), and
`ProvenancePolicy(require_hybrid=0/None/"")` switched the hybrid
requirement off so a single-algorithm downgrade constructed and
passed `check()`. Both flags must now be real bools (explicit
`True`/`False` unchanged); `allowed_algorithms` must be a non-empty
tuple/list, not a bare string/generator. No format/codec change.
Directed 151 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/writer.py`
`aea93585d88176012877515b6da4e7525135d6ba6da762d2c5f10fa01c102780`;
`hpsi/provenance.py`
`d37699db3d1004b8ff950d80993919144fc168f19b3bd70a049fd3c86a319e83`;
`tests/test_file_io_hardening.py`
`a5fb1f440712c3a437ba4078ea472f1ee4cf56f26d668ae0139e8d2c20bad2e8`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 27, 2026-12-15)

Base HEAD before round 27: `fc8c68a0c7fdd2993364ac4d0471237d971420de`.
Round 27 (`2026-12-15-pregate-purpose-evidence-27.md`) closes
provenance-policy rewriting by alias: a caller-held
`allowed_algorithms` list stayed aliased in the frozen policy, so
mutating it swapped `ed25519+mldsa65` for the weaker
`ed25519+mldsa44`, which then passed `check()`; now copied to a
tuple at construction. Non-policy objects (duck-typed permissive
`check()`, `False`, `"strict"`) are refused fail-closed at all
verify entry points before crypto/file access, and non-dict
`claims` are refused instead of silently dropped by `claims or {}`.
No format/codec change. Directed 106 tests OK, 6 skipped (ML-DSA
absent here); wider run 82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`6adb381b0dc9175e2370777e5621f56440222b623f1ad5035c6cdd0e6ade81c3`;
`tests/test_file_io_hardening.py`
`41106958514f2d7f0c378f07757e8371ae284b471a380254a31e0e6bb5190a1b`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 28, 2026-12-15)

Base HEAD before round 28: `ad361d6a64743b93e6d5e95a9420aacc559ff3ed`.
Round 28 (`2026-12-15-pregate-purpose-evidence-28.md`) closes
key-identity spoofing by class name: `_key_algorithm` trusted
`type(key).__name__`, so a spoof `Ed25519PublicKey` with a no-op
`verify()` verified a forged envelope as a pinned trusted key and
a spoof `Ed25519PrivateKey` could mint one; identity is now
isinstance against the backend classes, private/public
distinguished at every entry point, and
`sign_container_file(no_clobber=...)` must be a real bool before
file access. No format/codec change. Directed 109 tests OK, 6
skipped (ML-DSA absent here); wider run 82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`1d24b16a7f18b61a2413077690eb901435a23077b50f7e7f6db23834175dc63d`;
`tests/test_file_io_hardening.py`
`21d006ba5618c54e24a559919b02c4faeeeb0ffab2a3a104f3aa4133d9d90461`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 29, 2026-12-15)

Base HEAD before round 29: `6b4ebd1a13f2fc31e021b5d70b0b27f8edb283b3`
(rounds 26–28 still local over remote snapshot `887e700`; connector
push approval expired again, Lucas asleep — push pending approval,
not forced/merged). Round 29
(`2026-12-15-pregate-purpose-evidence-29.md`) closes duck-typed
container leaks at provenance entry points: `None`/int key
collections leaked raw `TypeError`, bare string/dict iterated
per-character/per-key, duck tensors leaked `AttributeError` (or
were hashed before the writer's `TensorInput` gate), duck readers
leaked `AttributeError`; all now refuse fail-closed with
`ProvenanceError` before crypto/file access, generators and
trusted-`None` semantics preserved. No format/codec change.
Directed 112 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`4b915f2e48333c17b1680e21afd36947faa61212377c6c57819b66978f13403c`;
`tests/test_file_io_hardening.py`
`e453467dffa47f9420cc46d7854870b280e1cdc6c8b1d947b99c0325dcefbc70`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 30, 2026-12-15)

Base HEAD before round 30: `0289c0fdc2040d0aaee651ef08f4c4c978854cc1`
(rounds 26–29 still local over remote snapshot `887e700`; connector
push approval expired again, Lucas asleep — push pending approval,
not forced/merged). Round 30
(`2026-12-15-pregate-purpose-evidence-30.md`) closes validation
masking by absent crypto: algorithm/key-file/envelope schema and
policy now refused as malformed before crypto load in
generate/load/verify, `envelope_tensor_bytes` requires a dict,
`check_identity_claims` and `strict_json_loads` fail closed
whole-message on malformed types. No format/codec change.
Directed 117 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`3c8f69f5063368751cade1772d6d8c8422102de097d938a3f3973e0fee216696`;
`hpsi/identity.py`
`c979d923ac1d69116a4826e77ec67e94e6ab9b6143234137ac4f9941b716b7a2`;
`tests/test_file_io_hardening.py`
`52ff9ae973604de66313ce8a07c713808cfcca461860409e323033a5cc0eef20`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 31, 2026-12-15)

Rounds 26–30 pushed as remote snapshot `049cd082` over `887e700`
(connector approval granted, no force/merge). Round 31
(`2026-12-15-pregate-purpose-evidence-31.md`, local on top of
`7679576`): signer mirrors the writer TensorInput gate before
hashing/crypto (malformed fields leaked raw TypeError/ValueError;
invalid/reserved tensors would be signed), `sign_manifest` and
`export_private_keys` validation before crypto load, round-trip-
rewritten manifests refused. No format/codec change.
Directed 119 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`0b4e858955db3ee0417f92839f4e34af356648683bb107c4ce6a8f5ae699a6c4`;
`tests/test_file_io_hardening.py`
`1e273cb18cabd04a33e22d143a47fa776436a309fefbbfc3efd859c3dfbe1d83`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 32, 2026-12-15)

Round 31 pushed as remote snapshot `f7e47f4` over `049cd082`
(connector approval granted, no force/merge). Round 32
(`2026-12-15-pregate-purpose-evidence-32.md`, local on top of
`dda237a`): cast memoryview signed element count instead of
nbytes as logical_bytes (signed container could never verify),
released memoryview leaked raw ValueError, `sign_container_file`
masked empty keys/bad claims behind file access, `public_keys([])`
silently returned `()`. No format/codec change.
Directed 122 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`9f1b56c8af7bc89e6eb735f522a0effe92d348833d88f6bfd6c0370122f3133e`;
`tests/test_file_io_hardening.py`
`cea4bc818106f860c856f523166c89116e55dd9571450632a2c511b01aa36711`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 33, 2026-12-15)

Round 32 pushed as remote snapshot `2bca55d` over `f7e47f4`
(connector approval granted, no force/merge). Round 33
(`2026-12-15-pregate-purpose-evidence-33.md`, local on top of
`9f3de48`): `ProvenancePolicy` subclass overriding `check()`
configured the hybrid downgrade away past the isinstance gate,
and an `HpsiReader` subclass could fabricate the payload the
manifest is recomputed from; both gates now exact-type. No
format/codec change.
Directed 124 tests OK, 6 skipped (ML-DSA absent here); wider run
82 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`9ac6a691e9507a55f7a2e7dc9b6b74f6ffa09d2aed80c48aecc40130810f4567`;
`tests/test_file_io_hardening.py`
`537bc4fde1af0df8b23e589557ebb1ec7f14ffd51eb27940e072f56c7314c6e7`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 34, 2026-12-15)

Round 33 pushed as remote snapshot `9a222e0` over `2bca55d`
(connector approval granted, no force/merge). Round 34
(`2026-12-15-pregate-purpose-evidence-34.md`, local on top of
`39d55a7`): `TensorInput` subclass with shifting `data` signed
`logical_bytes=4` over an 8-byte hash, and `Limits`/`KernelLimits`
subclass properties could return inf caps after validation; all
gates now exact-type. No format/codec change.
Directed 126 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`41c6b2299c1137e6a5de3a0f378a1710c4b4d9e2aa6de2fbc7bf9c84b12bfdd0`;
`hpsi/writer.py`
`b04da274f1433f26107d6325dde62bb80fa997b44cc0172a0c122a26de14f839`;
`hpsi/reader.py`
`81097aee6d345c798e0c4617b3e99058d46513977632eb85320464338fe1753e`;
`hpsi/codec.py`
`e53537121cfa4b1a0eafd25e860ab25e1a50c14848b74fd957063d1480bead4b`;
`tests/test_file_io_hardening.py`
`ed41228bb7afb363b5add587e038405dfebe83a5e312a95636580e401f614cc4`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 35, 2026-12-16)

Round 34 pushed as remote snapshot `44ae3b6` over `9a222e0`
(connector approval granted, no force/merge). Round 35
(`2026-12-16-pregate-purpose-evidence-35.md`, local on top of
`4d52ee6`): str-subclass tensor name with forged `encode()` wrote
the reserved `hpsi.provenance.envelope` directory name bypassing
the R-2a gate, and str-subclass dtype with shifting `__eq__`
leaked raw `KeyError`; name/dtype gates now exact-type. No
format/codec change.
Directed 128 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/format.py`
`b6c6fe473736bc5722efe1c1649a7695e44dac5462d3803074f14adbcf6304d5`;
`hpsi/provenance.py`
`0d13dbeffdf15ed471208cd8885ce43efb1c06857ac24d64b803d8bdb6ac4db4`;
`hpsi/writer.py`
`c0213e5c2692f300d3c0102e9fd457892d4a38d0b01baaefdebb17f17033eadf`;
`tests/test_file_io_hardening.py`
`b2fa6130d7a67d31888a8ee63a32bde8b69efb74ff47d3f615980dfa59eb8129`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 36, 2026-12-16)

Round 35 pushed as remote snapshot `7e73253` over `44ae3b6`
(connector approval granted, no force/merge). Round 36
(`2026-12-16-pregate-purpose-evidence-36.md`, local on top of
`d37c84d`): str-subclass `allowed_algorithms` entry with shifting
`__eq__` validated as ed25519+mldsa65 yet matched
ed25519+mldsa44 in `check()` (weaker hybrid never configured
passed the exact allow-list), and bytes/bytearray-subclass
`__len__` forged the signer length gate (logical_bytes=2 over an
8-byte hash); algorithm gate now exact-type, signer length reads
the true buffer. No format/codec change.
Directed 130 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/provenance.py`
`f5d4dd431c8de93798dd84c0cf97e280d982b1b39e61fe05f9ff1502c7267d06`;
`tests/test_file_io_hardening.py`
`a978f68b2072b57e4ea03d30db2c4478c582e9f1ce4c9ab7e85736e467a0bcfc`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 37, 2026-12-16)

Round 36 pushed as remote snapshot `a3450da` over `7e73253`
(connector approval granted, no force/merge). Round 37
(`2026-12-16-pregate-purpose-evidence-37.md`, local on top of
`fa8c351`): str-subclass names with lying `__hash__` were distinct
set/dict members, so `check_unique_names` admitted duplicates and
`check_identity_claims` admitted one name claimed by two entries
(R-2 bypass); shifting-`__iter__` list hid duplicates from
validation. Identity gates now exact-type; signer keeps round-35
invalid-name message. No format/codec change.
Directed 131 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/identity.py`
`bdcac383493e69f5607adf65d542a1f9413c2f9c4154db1e91a4c1d7583b89f9`;
`hpsi/provenance.py`
`81da5b34052c0f4692f4f24e71945684868cff6c515f2fc8aaca1676dd69a532`;
`tests/test_file_io_hardening.py`
`6ecc77845985eb6d3c1c67bf1bd3209c0c3b8efc2f31301c5d666f5075f840a4`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 38, 2026-12-16)

Round 37 pushed as remote snapshot `b96dbc5` over `a3450da`
(connector approval granted, no force/merge). Round 38
(`2026-12-16-pregate-purpose-evidence-38.md`, local on top of
`1b65f48`): shifting-`__iter__` `allowed_algorithms` validated as
ed25519+mldsa65 then stored ed25519+mldsa44, which `check()`
accepted (downgrade never configured); lying-`__len__` writer
tensors iterated 2 past `max_tensors=1`; shifting shape validated
(4,) then stored (8,) over 4 bytes (reader rejects it); shifting
signer tensors hid a TensorInput subclass from the exact-type
gate. Container/shape gates now exact-type. No format/codec change.
Directed 132 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/format.py`
`511d507630437dec5fa7de07ef5a2b1db58e597d4646904f361522efe02b01a5`;
`hpsi/provenance.py`
`977488004716322a86ba916651a3902543a49f5eaf368954a8c7d85ed456f550`;
`hpsi/writer.py`
`cb8cb1ac8a27f37a02171d009f1480d67a42ec9722047272d0f713fbbc0d2828`;
`tests/test_file_io_hardening.py`
`3cf9d9b6d4db185eaee3528886aa0d54a42823ca19a649ff95b68f9bb79ad593`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 39, 2026-12-16)

Round 38 pushed as remote snapshot `bd3d405` over `b96dbc5`
(connector approval granted, no force/merge). Round 39
(`2026-12-16-pregate-purpose-evidence-39.md`, local on top of
`525dc8d`): int-subclass `Limits` cap with lying `__lt__`
disabled `max_tensors=1` (two tensors built); lying
`block_size` passed as 0 (raw ZeroDivisionError) and 10**9
(over cap); lying `mode` 0o1755 applied the sticky bit past
0..0o777; reader `locate_flat` 999 returned an out-of-file
payload offset, forged hash/eq read block 0 for id 999 and
resolved name "zzz" to "a", shifting coords reported [3] for
coord 0. Int/str/container gates now exact-type. No
format/codec change.
Directed 133 tests OK, 6 skipped (ML-DSA absent here); wider run
86 OK, 11 skipped.
SHA-256: `hpsi/format.py`
`536614512b64d0228d19f022dfbc2be8dde4b95721f92a89516f26a8e419f9a4`;
`hpsi/reader.py`
`ca69fe3628ee250716482460ce64bf7dbbdd92a36ed0f7791ea8f77f307a19b2`;
`hpsi/writer.py`
`e9716f467364d187d615efd9376bbb4e5bae125e0c7b5f00985c7fa6e9c99668`;
`tests/test_file_io_hardening.py`
`3f628d69c32f65c8fb39772b4f811ba8b5d8cd8d6408043a1b90456dac1dbfbd`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 40, 2026-12-16)

Round 39 pushed as remote snapshot `12d7c1d` over `bd3d405`
(connector approval granted, no force/merge). Round 40
(`2026-12-16-pregate-purpose-evidence-40.md`, local on top of
`af68e6e`): hostile experimental-manifest structure trusted by
`load_encoded` -- `layers=-1` loaded as a model (vacuous QKV
partition), huge `layers` forced `residual_names()` to
materialise that many strings (allocation DoS), non-object
manifest/sections and malformed specs leaked raw
AttributeError/KeyError/TypeError past the ValueError contract.
Manifest schema now fail-closed (layers exact int bounded by
tensor count; spec schema after R-2 identity claims so D4
messages keep precedence). No format/codec change.
Directed 139 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`077be4a6e4a15bb4d69d10b9d417cf8b138a9a7af14c0955667458fbbea47249`;
`tests/test_identity_uniqueness.py`
`26c6266faca2d5691daf5951d0ce414f1f2665891d0c0fba70e5b8acad797e60`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 41, 2026-12-16)

Round 40 pushed as remote snapshot `b26bb27` over `12d7c1d`
(connector approval granted, no force/merge). Round 41
(`2026-12-16-pregate-purpose-evidence-41.md`, local on top of
`adecc1a`): manifest without `residual`, embedding spec with
missing/unknown `kind` (unknown-kind check sat behind tensor
lookups), and manifest tensors absent from the container leaked
raw KeyError past `load_encoded`'s ValueError contract. Now
fail-closed (kind validated in spec schema after R-2 identity
claims; missing tensors refuse as ValueError). No format/codec
change. Directed 139 tests OK, 6 skipped (ML-DSA absent here);
wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`f4d7f458fac66ad943b7444a776b74592b359bbbc8bc10d1b83093c9d815d5e5`;
`tests/test_identity_uniqueness.py`
`ab76afc767e9354349ddf19d7e4ee0a62eac4f6cd0a9a9f32993760fe7993839`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 42, 2026-12-16)

Round 41 pushed as remote snapshot `952b889` over `b26bb27`
(connector approval granted, no force/merge). Round 42
(`2026-12-16-pregate-purpose-evidence-42.md`, local on top of
`faff794`): derived entropy shapes in a hostile manifest were
trusted by the rANS decoders before rep validation -- tiny
container with `codes_shape=[1,10**5,10**5]` forced a 9.31 GiB
allocation (raw MemoryError past the ValueError contract); aux
scales/codebooks shapes likewise, missing derived shape leaked
KeyError. Derived shapes now must match their spec (writer
invariants) in the spec schema after R-2 identity claims. No
format/codec change.
Directed 146 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`c67f0c1ff4b31f3e1d3d58bcd744d80495a9c8b18aa199dc8cce8573c1b07c69`;
`tests/test_identity_uniqueness.py`
`30526860fa4e995a496a1970c834b27319a7fe0cd036cce572e9234765b28d9f`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 43, 2026-12-16)

Round 42 pushed as remote snapshot `0a5e713` over `952b889`
(connector approval granted, no force/merge). Round 43
(`2026-12-16-pregate-purpose-evidence-43.md`, local on top of
`f2f8b4b`): manifest kind and per-spec entropy flags were
independent on load though the writer derives kind from them --
a v3 manifest with plain coded tensors (12 stored bytes) loaded
with stored payload 0, zeroing the honest-payload number by
relabelling. Spec schema now requires entropy_lengths iff
v3/v4, aux_lengths iff v4, no embeddings under v1. No
format/codec change.
Directed 147 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`11bed848ad58c80954278957e2d1f17a7cc4cdaed729e5232283199ebfb1bb58`;
`tests/test_identity_uniqueness.py`
`c5cb42cc8380420a31dcd9433c0a3c8c2bc28b1cff1d0468efb03fe728551976`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 44, 2026-12-16)

Round 43 pushed as remote snapshot `c1f1784` over `0a5e713`
(connector approval granted, no force/merge). Round 44
(`2026-12-16-pregate-purpose-evidence-44.md`, local on top of
`22eab38`): the both-embeddings check sat only on v2, so a v3
manifest coding one embedding with the other raw loaded with
embeddings payload counting only the coded one (16 vs 16+32
stored), and a foreign embedding name dropped both raw
embeddings (64 bytes) from the count. Spec schema now requires
coded embeddings exactly both EMBED_NAMES under every kind. No
format/codec change.
Directed 148 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`1784efe2215cb8076623e482fa2e1dfc6717c5b6f00581354ba49a75e4efe1d4`;
`tests/test_identity_uniqueness.py`
`75c9e8cca751a49e15ae70447bcc20205ff39bccf49cb0aea8623097a8c39cec`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 45, 2026-12-16)

Round 44 pushed as remote snapshot `4134d4c` over `c1f1784`
(connector approval granted, no force/merge). Round 45
(`2026-12-16-pregate-purpose-evidence-45.md`, local on top of
`91864e7`): a residual QKV absent from `raw` loaded though the
writer already refused it -- `linears_payload_bytes` leaked raw
KeyError under v1, and the v3 stored-payload sum raised it during
load, past the ValueError contract. Load partition check now
requires residual present in raw. No format/codec change.
Directed 149 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`92bb3edbc4050946b194db167fb195cc3e6c772793498b5810e286f06ca1114f`;
`tests/test_identity_uniqueness.py`
`fd1c13806609e992689221e570f43421d28c9661cae548fb38b4642e4bf4f0ea`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 46, 2026-12-16)

Round 45 pushed as remote snapshot `402170d` over `4134d4c`
(connector approval granted, no force/merge). Round 46
(`2026-12-16-pregate-purpose-evidence-46.md`, local on top of
`bb35121`): coded embeddings are both-or-none on load (round 44)
but `write_encoded` accepted one/foreign embedding and produced a
container `load_encoded` refused. Writer identity validation now
mirrors load, refusing before any file is written. No format/codec
change. Directed 150 tests OK, 6 skipped (ML-DSA absent here);
wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`861180321fe03e969ddf02972d0825e2f865b76fd6466574f619982a4eb12365`;
`tests/test_identity_uniqueness.py`
`04221639eddfdae90b3831ce960507cb0cdf649aa954f520c57447a5e9cc083a`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 47, 2026-12-16)

Round 46 push attempted once via connector snapshot; approval
card expired, action not performed, not retried. Round 47
(`2026-12-16-pregate-purpose-evidence-47.md`, local on top of
`9028345`; rounds 46-47 local over remote `402170d`): load bounds
`layers` by tensor count (round 40) but `write_encoded`
materialised `residual_names(layers)` unbounded --
`layers=2_000_000` with no tensors took 6.3 s / 624 MiB before
refusal. Writer now bounds layers by coded+raw count before
materialising names. No format/codec change. Directed 151 tests
OK, 6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`6b8f72262a750408b39b1145d2ac1b87e59505b64315999411f811db6926ea59`;
`tests/test_identity_uniqueness.py`
`39eb97ad225b65d9376c4eb5855ee1f5999a0ac44534741f2b909ecad402c594`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 48, 2026-12-16)

Rounds 46-47 push attempted once via connector snapshot; approval
card expired, action not performed, not retried. Round 48
(`2026-12-16-pregate-purpose-evidence-48.md`, local on top of
`5074df1`; rounds 46-48 local over remote `402170d`): top-level
manifest `stages`/`group` were unchecked on both sides --
missing/-1/0/"x"/1.5/True loaded and were emitted by
`write_encoded`, though the writer always emits both and
`quantize_model_embeddings` reads `manifest["stages"]` (missing
leaked raw KeyError downstream). Load schema and writer
validation now require exact ints >= 1, writer refusing before
any file. No format/codec change. Directed 152 tests OK,
6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`ac045f64fcd93d9f6710c7fee95c6e3af5c76edbd2a6a10a507b917d5b331aed`;
`tests/test_identity_uniqueness.py`
`167402fc6fa16e40b8208aeadd15feeaffeac7a546eac42786772998d5184cb0`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 49, 2026-12-16)

Rounds 46-48 push attempted once via connector snapshot; approval
card expired, action not performed, not retried. Round 49
(`2026-12-16-pregate-purpose-evidence-49.md`, local on top of
`1168939`; rounds 46-49 local over remote `402170d`):
coded-embedding kind per name was unchecked on both sides -- a
scaled_additive embed_in (swapped/both scaled) wrote and loaded,
then forward leaked raw AttributeError from `_EmbedLookup`
(`rep.bits`), though producers always emit embed_in INT and
`_forward` supports an INT or scaled head. Load spec check and
writer validation now pin embed_in to INT (head INT|scaled),
writer refusing before any file. No format/codec change.
Directed 153 tests OK, 6 skipped (ML-DSA absent here); wider run
81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`3020b280fd3b9147cc3e6f65f7fd841697a6d5fd8a4a7bab3472beced0bfadab`;
`tests/test_identity_uniqueness.py`
`62b101d0fa4158c60e9469b56dba63816f0ce1815efb7052057ed364688c0d94`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 50, 2026-12-16)

Rounds 46-49 push attempted once via connector snapshot; approval
card expired, action not performed, not retried. Round 50
(`2026-12-16-pregate-purpose-evidence-50.md`, local on top of
`31ad4db`; rounds 46-50 local over remote `402170d`):
coded-rep/raw value types were unchecked on write, though load
constructs exactly scaled_additive coded reps and f16 raw
tensors -- an INT/object coded rep or list raw leaked raw
AttributeError, and big-endian f16 raw wrote silently, loading
back as different values. Writer validation now requires
ScaledAdditiveRepresentation coded reps and native-float16
ndarray raw values, refusing before any file. No format/codec
change. Directed 154 tests OK, 6 skipped (ML-DSA absent here);
wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`e4895f6a2defed23a6209cc64c1b0c1d805a48777bce120b71b1f1c82cf36c76`;
`tests/test_identity_uniqueness.py`
`11848e485798048b762d8a2c3940c64fdc95edbbd0e0bc3dfa5b2e998edd7619`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 51, 2026-12-16)

Rounds 46-50 push attempted once via connector snapshot; approval
card expired, action not performed, not retried. Round 51
(`2026-12-16-pregate-purpose-evidence-51.md`, local on top of
`3e43eb6`; rounds 46-51 local over remote `402170d`):
rep internals were trusted on write once the rep type checked
out (round 50), though constructors validate them and kernels
re-check mutated reps -- big-endian codebooks/scales mutated in
via `object.__setattr__` wrote silently, loading back as
different values, and a mutated shape produced a container load
refused. Writer validation now revalidates every coded/embedding
rep's internals via the base class, refusing before any file.
No format/codec change. Directed 155 tests OK, 6 skipped
(ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`0169d8bad9fa4edcf33b352379d06adc2b5154df19fe21ef5679bdaedc9cb5ae`;
`tests/test_identity_uniqueness.py`
`124375c3913a8dbe64c6ee35b472bb03a4844d04780cb0fc29f56ef73fa398df`.
Status unchanged: `R-2 not declared closed`, B3.6 mapping retired
(not redefined), `OD-01 ratification pending`, `G9 not executed`,
`no general GO`, CI not green (workflow push 403).

## Snapshot update (round 52, 2026-12-16)

Rounds 46-51 push attempted once via connector snapshot; the
service restarted during the call, read-back confirmed remote
still at `402170d` (not performed), not retried. Round 52
(`2026-12-16-pregate-purpose-evidence-52.md`, local on top of
`04a9b90`; rounds 46-52 local over remote `402170d`):
the entropy cache was keyed by tensor name alone, so replacing
a rep after `linears_payload_bytes` populated the cache wrote
the old codes/scales silently (codes swapped 0→1 loaded back
as 0), and a poisoned cache entry was trusted. Cache entries
now carry a blake2b content fingerprint and are recomputed on
mismatch. No format/codec change. Directed 156 tests OK,
6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`22335b7dcbf8513117d8d59292cd212cc9e784056844464add8fb578b42461ee`;
`tests/test_identity_uniqueness.py`
`3810d2b8df2e5de6bde41d6340e78f25ee0b8a03288218268b27bcfd6cf27fc8`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 53, 2026-12-16)

Rounds 46-52 push attempted once via connector snapshot; the
approval card expired (`approval_expired`, not performed), not
retried. Round 53
(`2026-12-16-pregate-purpose-evidence-53.md`, local on top of
`5247828`; rounds 46-53 local over remote `402170d`):
coded codebooks/scales and embedding codebooks went to
`.tobytes()` directly, unlike every other tensor
(`ascontiguousarray` strips ndarray subclasses), so a subclass
with a lying `tobytes()` mutated into a rep wrote 7.0 where the
rep held 1.0, silently. The three sites now route through
`ascontiguousarray`. No format/codec change. Directed 157 tests
OK, 6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`3dce1845bd8ba1dfbe56426cb612bfa5008d6c4f0ef03058cef102511a68ee73`;
`tests/test_identity_uniqueness.py`
`80bdf5762a309cb689f7c7331743981fec075a195a29e5b6e9f282ca0c2bac4d`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 54, 2026-12-16)

Rounds 46-53 push attempted once via connector snapshot; the
approval card expired (`approval_expired`, not performed), not
retried. Round 54
(`2026-12-16-pregate-purpose-evidence-54.md`, local on top of
`66f1e01`; rounds 46-54 local over remote `402170d`):
dict-subclass views of reps/embed_reps/raw diverged between
validation (keys/values), manifest/tensor loops (`items()`) and
entropy paths (`__getitem__`), so an overriding subclass wrote
7.0 / codes 1 where the model held 1.0 / codes 0, silently.
`write_encoded` now snapshots plain dicts and the residual
sequence once before validation. No format/codec change.
Directed 158 tests OK, 6 skipped (ML-DSA absent here); wider
run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`edf327844263cc43ccdb8a3aa5fe5e7e5e9f8da42cb7d592cfbfac294deb0e65`;
`tests/test_identity_uniqueness.py`
`c4116d691b8ca66e2f39e5323c3234ed08ffb0f3541383b6baa3c2e170426ebe`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 55, 2026-12-16)

Rounds 46-54 push attempted once via connector snapshot; the
approval card expired (`approval_expired`, not performed), not
retried. Round 55
(`2026-12-16-pregate-purpose-evidence-55.md`, local on top of
`68f5fa0`; rounds 46-55 local over remote `402170d`):
non-bool `entropy_codes`/`entropy_aux` were truthiness-tested
at several write sites with no type check, so a flipping
`__bool__` wrote a v3 manifest over plain tensors that
`load_encoded` then refused, and `"yes"`/`1` silently selected
entropy. Validation now pins exact `bool` before any file is
written. No format/codec change. Directed 159 tests OK,
6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`6b7641805eac439c23f67c370768a9a6e17fde3e2b94da7e75cd70e9b0bc7290`;
`tests/test_identity_uniqueness.py`
`fd5a47522c8203f4706f8ee52aab751c407b0ff72bb501e4a90338d64c826600`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 56, 2026-12-16)

Rounds 46-55 push attempted once via connector snapshot; the
service restarted mid-call, read-back remote still `402170d`
(not performed), not retried. Round 56
(`2026-12-16-pregate-purpose-evidence-56.md`, local on top of
`7e6847e`; rounds 46-56 local over remote `402170d`):
`layers` was isinstance-checked only on write (stages/group
exact int round 48, entropy flags exact bool round 55, load
already exact int), so an int subclass with lying
`__gt__`/`__lt__` bypassed the round-47 bound and
materialised `residual_names(300_000)` (~1.1 s) before
refusal. Validation now pins exact `int` before any file is
written. No format/codec change. Directed 160 tests OK,
6 skipped (ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`d65516808136aeb22c04a95e6b416e719682bd6fef6bf66e84e2bd7d5661050e`;
`tests/test_identity_uniqueness.py`
`b707759517760dcaf4474443d883cc40f2eedea2677a6287c26683f1583ed820`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 57, 2026-12-16)

Rounds 46-56 push attempted once via connector snapshot; the
approval card expired (`approval_expired`, not performed), not
retried. Round 57
(`2026-12-16-pregate-purpose-evidence-57.md`, local on top of
`ba62806`; rounds 46-57 local over remote `402170d`): rep
`shape`/scalar fields were revalidated (round 51) but not
exact-type pinned, so a tuple subclass mutated in after
construction with a lying `__iter__` validated as (4, 4) yet
wrote manifest shape [999, 999], a container `load_encoded`
then refused. Validation now pins exact tuple-of-exact-ints
shape and exact-int dim/group/bits before any file is written.
No format/codec change. Directed 161 tests OK, 6 skipped
(ML-DSA absent here); wider run 81 OK, 11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`d71560b157e76043264ea7e6cccebb66dd969eec969a9a9d4f8cacb7320d5484`;
`tests/test_identity_uniqueness.py`
`468334603bb74b29f00521e65fda65f0e9d60affb7f115624c66c570199132ff`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).

## Snapshot update (round 58, 2026-12-16)

Rounds 46-57 push attempted once via connector snapshot and
approved: remote `437b33d` over `402170d`, no force/merge.
Round 58
(`2026-12-16-pregate-purpose-evidence-58.md`, local on top of
`3e50b75`; remote `437b33d`): scaled rep `stages` is a derived
property serialised into the manifest but was not pinned to the
validated stage count, so a subclass overriding it to 999
validated via the base class yet wrote manifest stages=999 over
1-stage tensors, a container `load_encoded` then refused.
Validation now pins exact-int stages equal to `codes.shape[0]`
before any file is written. No format/codec change. Directed
162 tests OK, 6 skipped (ML-DSA absent here); wider run 81 OK,
11 skipped.
SHA-256: `hpsi/experimental_pipeline.py`
`4b369fe49694b432a6f6c66cb051cdd3b82e1595cadd5cc59a1b026605c0df82`;
`tests/test_identity_uniqueness.py`
`11198a39a790fa328b546dc76a7e7062e5699b987b9156f00ec944e92fe4b395`.
Status unchanged: `R-2 not declared closed`, B3.6
mapping retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green (workflow
push 403).
