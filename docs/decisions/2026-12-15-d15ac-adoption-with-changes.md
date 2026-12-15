# D-15AC adopted WITH CHANGES — pre-registered amendment (2026-12-15)

Owner decision (Lucas, 2026-12-15): adopt the historical D-15AC plan
(`docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md`
on `origin/feat/hpsi-v0.2-p0-4-smollm2-t0`, SHA-256
`c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110`)
**with changes**, preserving intent, order and rigor; updating
fixture/model to the current state; no threshold loosened. This
record is written before any gate code. Baseline 2026-12-11 stands:
verifiable compacted runtime/data, blocks, mathematical location.
Current G0 (alloc86, 3.5032x, pythia-70m-deduped fixture verified,
approved within stated scope) and current G1 (block access
0.043%/0.23%, approved with restrictions) are unchanged and are not
a general GO. No merge/deploy/release/license/workflow push.

## Intent preserved

R-2: one parameter name must not belong to two identities in one
manifest, at the parser/admission boundary only (D1-A). Residuals
R-2a (self-alias), R-2b (intra asymmetry), R-2c (public-API
construction outside parser scope) stay OPEN unless Lucas closes
them at G9. B3.6 stays BLOCKED (OD-10, owner's separate stage).
Gate order G2→G3→G4→G5→G6→G7→G8→G9, no skipping; completing a
gate never authorizes the next beyond this named authorization:
Lucas's adoption authorizes R2-G0/R2-G1 re-baseline and G2–G7
execution on this branch. G8 needs an independent auditor
(auditor ≠ implementer) — not covered, cannot be self-declared.
G9 is Lucas's decision, never the implementer's/auditor's.

## Changes (each recorded; none loosens a threshold)

1. **Naming collision resolved.** Historical D-15AC gates are
   renamed `R2-G0`/`R2-G1` (baseline/fixtures) to distinguish them
   from current G0/G1; G2–G9 keep their numbers (no current
   G2–G9 exist). Audit gaps `G-1…G-9` (B3.1–B3.5) are renamed
   `GAP-1…GAP-9` in all new references; historical documents are
   not rewritten. Fixture cases `G01…G18` become `R2C01…R2C18`.
2. **Codebase updated to current state.** The v0.2 Rust crates and
   manifest v1/v2/v3 parsers do not exist on this branch; porting
   them would be a merge-scale change Lucas did not order. The
   three historical dialects map to the three current admission
   surfaces: (a) experimental/provenance JSON manifests (newest,
   G2), (b) container writer input + reader directory parser
   (oldest, G3), (c) CLI (exit-code parity, G7). Rust/Python parity
   becomes writer/reader/CLI parity with byte-exact diagnostics.
   Aliases/`role_evidence` do not exist in the current format;
   their cases map to: duplicate tensor name, duplicate JSON keys
   (currently last-wins — a real hole), one logical name in two
   manifest sections (`coded`/`embeddings`/`raw`), a derived
   tensor name (`<name>.codes` etc.) claimed by two identities,
   and reserved-name collision (`hpsi.experimental.manifest`,
   provenance tensor). No alias feature is invented.
3. **Fixture/model updated.** Model fixture = current
   pythia-70m-deduped/alloc86 evidence (unchanged, outside Git);
   identity fixtures are new synthetic cases
   (`tests/fixtures/identity_uniqueness_cases.json`), labelled
   synthetic, never G0 evidence. Historical counts (19 v1 6/13,
   15 v2 6/9, 74 v3, 21 D6-B) do not exist here and are not
   claimed; the adapted matrix is T01–T20 over current surfaces
   with per-case expected verdict/message as authority (OD-07).
4. **OD-01 resolved per D-15AC recommendation** under the
   adoption-with-changes mandate, for Lucas to ratify at G9: the
   D4 template is the whole message, no `{entry}: ` prefix:
   `alias "<alias>" of "<alias_entry>" names the canonical tensor
   "<canonical_entry>"; one name belongs to one parameter`, with
   canonical JSON-string encoding `q(x)=json.dumps(x,
   ensure_ascii=False)`, no trim/case-fold/Unicode normalization.
   Duplicate-name diagnostics use the same whole-message rule.
5. **OD-02/03/08 per recommendation:** no normalization of
   surfaces that already reject with their own text beyond the
   identity diagnostic; no production converter (G5 is a
   test-only oracle, `REFUSED_T15C1` outside its conditions);
   no D6-B rerun. OD-04/05/06/10 (residual acceptance, B3.6)
   remain Lucas's at G9.
6. **Documentary divergences fixed in this slice:** README said
   G1–G9 remain ahead and D-15AC not adopted (G1 is approved with
   restrictions; D-15AC now adopted with changes);
   `docs/launch-checklist.md` same; `docs/ci/README.md` said local
   validation awaited authorization (it was authorized and run;
   CI on GitHub is still NOT green — workflow push 403, no
   workflow push attempted).

## Gate criteria (adapted, thresholds unchanged)

- **R2-G0** baseline+authorization: this record; hashes pinned.
- **R2-G1** fixtures+AC1 inventory: R2C01–R2C18 fixture with
  target verdict/message per surface; loader test only (targets
  become executable at G2/G3, as in D-15AC §9.2).
- **G2** D4 message + JSON-manifest normalization (production):
  strict JSON (duplicate keys rejected, any depth), identity
  partition across manifest sections + derived tensor names,
  exact D4 diagnostic, order-invariant.
- **G3** D1-A on writer/reader (production): duplicate tensor
  name rejected both sides with the exact same whole message,
  order-invariant; no format/codec change.
- **G4** AC3 intra asymmetry (docs/tests only): characterize
  intra-section duplicates (e.g. `residual` list) and the
  writer/reader/JSON asymmetry; R-2b stays open; no production
  change, no silent uniformization.
- **G5** AC4 `T15-C1` test-only oracle: writer-accepted identity
  sets ≡ reader-accepted, exact refusal outside conditions; no
  production API/converter.
- **G6** AC5 self/reserved (docs/tests): reserved-name collision
  rejected/preserved per surface; R-2a stays open; no external
  compatibility claim.
- **G7** AC6 full matrix: T01–T20 adapted, R2C01–R2C18 green,
  CLI exit codes, encoding vectors (G15→R2C15) byte-exact,
  full suite run recorded; no historical fixture altered.
- **G8** independent audit: BLOCKED until an auditor ≠
  implementer is designated; audit package prepared at G7.
- **G9** Lucas decides close/keep R-2, D1–D7, B3.6. Not executed
  here.

Each gate: execute → evidence → audit against this record →
approve/correct → advance. A partial GO is never final.
