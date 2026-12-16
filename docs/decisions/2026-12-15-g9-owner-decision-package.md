# G9 decision record + R-2/B3.6 closure plan (2026-12-15)

## Owner decision (Lucas, 2026-12-15)

**G9 stays blocked until R-2 and B3.6 are closed.** G9 only
reopens with R-2 and B3.6 closed and auditable evidence. No final
or general GO is declared; no merge/deploy/release/license/
workflow push. This record supersedes the decision-package form of
this file: the questions below are no longer "close or keep" —
Lucas ordered closure work on R-2/R-2a/R-2b/R-2c and
unlocking/validating B3.6 under the D-15AC-adopted-with-changes
scope and prerequisites, without loosening any criterion. Closure
evidence still needs independent audit (auditor ≠ implementer,
as in G8) before G9 reopens; the implementer does not self-close
G9. Baseline 2026-12-11 and integral objectives unchanged.

## Evidence carried into closure (G0–G8)

Branch `experiment/alloc81-83` (PR #120). D-15AC adopted with
changes 2026-12-15 (amendment `ec69b80`, SHA-256
`4eff916db0001d0be23c7a836c55fea2dd25232d6a9c43ce9887aa5d006a548c`;
historical plan SHA-256
`c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110`).

| Gate | Result | Evidence |
|---|---|---|
| G0 | approved within stated scope (alloc86 3.5032x ≥ 3.50, T17/T15/T18/T10; alloc83 failure disclosed) | `2026-12-15-g0-validation.md`; fixture `3da38833…a33fd`; `g0_gate_final.json` `92ac3e3f…0c3d8` |
| G1 | approved with restrictions (open 0.043%, item one block 0.23%) | `2026-12-15-g1-validation.md`; container `6a658c77…dc5`; `block_access_alloc86.json` `b5b3fd8f…6662` |
| R2-G0/G1, G2, G3, G5 | approved | `ec69b80`, `e4fb570`, `bc7127e`, `cc678e8`; fixture `d7c44f5c…8a57` |
| G4, G6, G7 | approved with restrictions (R-2b; R-2a/R-2c; 613 tests 0 failures, 2 pytest-env loader errors, CI not green — workflow push 403) | `cc678e8`, `2490f6e`; characterization + validation docs |
| G8 | approved with restrictions (independent audit; OD-01 ratification pending = medium; G0 non-G0-09 items on historical evidence) | `147f188`; audit doc SHA-256 `f3ef662d…ecd2` |

Adaptation honesty stands: no v0.2 Rust/manifest v1–v3 on this
branch; parity proven is writer/reader/CLI byte-exact; historical
corpus counts (19/15/74/21) and Rust/Python parity not claimed; no
alias feature invented. OD-01 (D4 whole message) and the other
implementer resolutions under the adoption mandate (renames,
surface mapping, OD-02/03/08) remain for Lucas to ratify when G9
reopens — closure work below does not ratify them by itself.

## Closure criteria (pre-registered before closure code)

No criterion invented beyond the residuals' own definitions; no
threshold loosened; diagnostics keep the OD-01 whole-message rule.

- **R-2b** (intra asymmetry): duplicate entries in the manifest
  `residual` list are rejected at admission (`load_encoded`) with
  the exact duplicate-name whole message, order-invariant; the
  write side (`write_encoded`) rejects duplicate residual entries
  before writing, same message. Unique residual behaviour
  unchanged. Previously accepted duplicate-residual manifests now
  fail — that is the correction, disclosed.
- **R-2a** (self/reserved): reserved names
  (`hpsi.experimental.manifest`, `hpsi.provenance.envelope`) can no
  longer be claimed silently by ordinary tensors through the public
  writer: `build_container`/`write_container` reject them with an
  exact reserved-name whole message unless the caller explicitly
  passes `allow_reserved_names=True` (a conscious namespace claim;
  internal manifest/envelope paths do). Reader unchanged: stored
  reserved tensors are the manifest/envelope and remain readable;
  consumers stay fail-closed (manifest kind + identity claims +
  exact tensor set; signer rejects pre-existing envelope;
  provenance verify). Logical-identity use in manifest sections
  stays rejected (G2). No external-compatibility promise.
- **R-2c** (public-API construction): documented public entry
  points validate identity at call time, not only at a later
  writer: `sign_container_tensors` rejects duplicate tensor names
  with the exact duplicate-name message; `write_encoded` validates
  the full logical identity claims (coded/embeddings/raw sections,
  derived names, reserved names, residual duplicates) before
  writing, same diagnostics as admission. Private imports
  (`hpsi.writer._plan_container` etc.) are outside the public-API
  guarantee, as in any Python library; that boundary is stated,
  not hidden.
- **R-2**: residuals above implemented + existing R2C01–18/T01–20
  matrix and targeted suites green = closure evidence ready for
  independent audit. R-2 is not declared closed by the
  implementer; audit + Lucas reopening G9 close it (D-15AC §12.3).
- **B3.6**: unlock/validate only under a defined scope/criterion.
  Search performed 2026-12-15 (`git grep B3.6` over this branch
  and `origin/feat/hpsi-v0.2-p0-4-smollm2-t0` docs): B3.6 has **no
  substantive definition or criterion anywhere** — only `BLOCKED`
  state, OD-10 (release = owner's separate stage, D-15AC
  recommends not releasing), and adjacency to bridge/
  `VerifiedDocument`/`matvec`/runtime on the v0.2 Rust line that
  does not exist on this branch. Inventing a B3.6 criterion would
  violate the no-invented-criterion rule, so B3.6 cannot be
  unlocked or validated in this slice. Prerequisite for Lucas:
  define/adopt B3.6 scope + criterion for the current branch (or
  retire the mapping), then it gets its own gate cycle. Until
  then B3.6 stays `BLOCKED` and G9 stays blocked per his decision,
  even if R-2 closure evidence is complete.

## Out of scope

Merge, deploy, release/tag, announcement, license, workflow push,
production converter/API, alias feature, external-compatibility or
historical-parity claims, threshold changes, final GO. A final GO
would still require, beyond R-2+B3.6 closure: G9 decided, CI green
(Lucas grants Workflows permission), launch checklist (license,
monetization, security contact), evidence beyond G0 scope (larger
models, real corpus, GPU cost), and Lucas's explicit order.

## Closure evidence (implemented 2026-12-15, pending audit)

Pre-registered above in commit `8cd532b`, before closure code.
Implemented exactly per criteria; no format/codec change, no
threshold change, diagnostics whole-message (OD-01 rule):

- **R-2b**: `load_encoded` rejects duplicate `residual` entries
  (`identity.check_unique_names`, exact duplicate-name message,
  order-invariant); `write_encoded` rejects them before writing.
  Behaviour change disclosed: duplicate-residual manifests that
  were accepted now fail admission.
- **R-2a**: `build_container`/`write_container` reject reserved
  names (`identity.RESERVED_NAMES`, exact reserved-name message)
  unless `allow_reserved_names=True` explicitly claims the
  namespace; internal manifest/envelope paths and legitimate
  signed-container callers (tests/benchmark) pass it explicitly.
  Reader and fail-closed consumers unchanged; no external
  compatibility promise.
- **R-2c**: `sign_container_tensors` rejects duplicate names at
  entry (exact message, as `ProvenanceError`); `write_encoded`
  validates full identity claims (sections/derived/reserved/
  residual) before writing — shared `_identity_claims` with
  admission, same diagnostics. Private imports remain outside the
  public-API guarantee (stated boundary).
- **Tests**: new `TestResidualClosure` (4 tests: R-2b both orders,
  R-2a silent-claim rejection + explicit claim + reader roundtrip,
  R-2c signer duplicates, R-2c write-side validation with no file
  created). Targeted run: `python3 -m unittest
  tests.test_identity_uniqueness tests.test_container
  tests.test_experimental_pipeline tests.test_cli_provenance
  tests.test_block_access tests.test_cli_fuzz
  tests.test_g0_09_proposal tests.test_synthetic_fixture
  tests.test_provenance_mldsa` → 74 tests OK, 17 skipped
  (ML-DSA/environment skips, pre-existing), exit 0. Full 613-test
  suite not re-run in this slice (G7 record stands for
  pre-closure code; auditor may re-run).
- **B3.6**: not unlocked, not validated — no definition/criterion
  exists to validate against (search recorded above). This is
  the remaining prerequisite Lucas must supply (define/adopt
  scope+criterion for this branch, or retire the mapping).

Status: `G9 BLOCKED (owner decision)`, `B3.6 BLOCKED (undefined)`,
R-2/R-2a/R-2b/R-2c closure evidence audited independently
(auditor ≠ implementer): PASS WITH RESTRICTIONS
(`2026-12-15-r2-independent-audit.md`); R-2 not declared closed,
no GO. Next blockers, in order: (1) Lucas defines B3.6 or retires
it; (2) Lucas ratifies OD-01 + adoption-mandate resolutions,
declares R-2 closed (or not) and reopens G9.
