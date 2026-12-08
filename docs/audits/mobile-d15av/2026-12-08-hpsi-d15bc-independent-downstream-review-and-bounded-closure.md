# HPSI D-15BC — independent downstream review and bounded-continuation closure

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Review basis:** D-15BA inventory + D-15BB claim matrix  
**Status:** `DOCUMENTARY_RECOVERY_TRACK_CLOSED_WITH_RESTRICTIONS`  
**AZ-3:** `PASS_WITH_RECORDED_DIVERGENCES`  
**AZ-4:** `CLOSED_WITH_UNRESOLVED_SOURCE_GAPS`

## 1. Executive result

The bounded documentary continuation has completed its planned stages:

- AZ-1 — remote evidence inventory: complete;
- AZ-2 — atomic claim decomposition: complete;
- AZ-3 — independent downstream review: complete with recorded divergences;
- AZ-4 — consolidated disposition: complete.

The review covered the eight mobile recovery artifacts and the 21 audit reports in the older audit directory. The 21 older reports were fetched from `feat/hpsi-core-container`; the six reports selected in AZ-1 received full-content review then, and the remaining 15 were fetched and examined in this continuation with attention to their conclusions, limitations, test/fuzz claims, release gates, and chronological dependencies.

**This closes the documentary recovery workstream only. It does not close the HPSI product, D-15 technical gates, missing-original source recovery, or production authorization.**

## 2. Scope and method

### 2.1 Repositories and branches inspected

- Repository: `LU9DI/.hpsi`
- Mobile documentary branch: `audit/d15av-mobile`
- Historical audit branch: `feat/hpsi-core-container`
- `main` was used only as the comparison base for the mobile branch.

### 2.2 Review operations

- Fetched all eight mobile branch artifacts.
- Fetched all 21 entries in `feat/hpsi-core-container/docs/audits/`.
- Inspected the complete contents of the six older reports selected in D-15BA and then fetched/reviewed the remaining 15 reports, focusing on claims relevant to architecture, test evidence, fuzzing, licensing, CI, packaging, release readiness, and archive reconciliation.
- Compared repeated claims across the reports by chronology and declared HEAD.
- Cross-checked D-15AN/D-15AO inherited claims against the evidence classes in D-15BB.
- Did not execute code or tests; this is an artifact/document review, not a local rebuild or runtime validation.

Git blob identifiers recorded in D-15BA are repository object identifiers, not SHA-256 digests of file bytes.

## 3. Independent review findings

### F-BC-01 — Historical approval is scoped to a historical Toolkit v0.1 state

**Severity:** High  
**Evidence:** `2026-11-10-hpsi-final-readiness-report.md`, §§12–14; `2026-11-08-hpsi-architecture-conformance-v01.md`, §§6–7; D-15BB BB-26, BB-30, BB-31.

The final-readiness report's `APROVADO` verdict is explicitly tied to historical audited state `a7f6006`. Its own scope describes HPSI v0.1 as a toolkit for containers, import, verification, and audit, not an inference runtime. It explicitly lists absent decoders for codecs 2–6, no inference runtime, no real-model validation, and other limitations.

**Disposition:** Confirmed. The historical `APROVADO` must not be generalized to later D-15 work or interpreted as production authorization.

### F-BC-02 — Contradictory historical statements about sustained fuzzing

**Severity:** High  
**Evidence:** `2026-11-06-hpsi-etapa-c2c-fuzzing.md`, §§4–7, 10; `2026-11-10-hpsi-final-readiness-report.md`, §§12–14; `2026-11-10-hpsi-consolidated-history-review.md`, §6.

C2c records two 3,600-second campaigns, one for `fuzz_header` and one for `fuzz_model_reader`, both completing with zero crashes. It also states that LLVM coverage was unavailable, libFuzzer counters are not LLVM coverage, and the runs do not prove completeness.

The later final-readiness report states that no sustained fuzz campaign had been completed and that the job only compiled the targets. The consolidated-history report separately says no sustained campaign was run **in that audit step**, which is not itself a contradiction with C2c. However, the broader statement in final-readiness conflicts with C2c's explicit campaign record.

**Disposition:** Unresolved documentary contradiction. The C2c report is direct surviving evidence that a campaign was reported as completed; this review did not reproduce the local logs or verify the original machine execution. Neither claim is silently discarded. The accurate bounded statement is: *C2c records completed one-hour campaigns with zero crashes; later readiness documentation says no sustained campaign was completed; the surviving reports do not reconcile this discrepancy.*

### F-BC-03 — CLI help/version and packaging statements are chronological, not current-state proof

**Severity:** Medium  
**Evidence:** `2026-11-07-hpsi-etapa-c2e-empacotamento-distribuicao.md`; `2026-11-08-hpsi-etapa-c2f-c1-cli-reconciliation.md`; `2026-11-08-hpsi-etapa-c2g-release-readiness.md`; `2026-11-08-hpsi-crates-publication-readiness.md`.

C2e reports that `--help` and `--version` were not implemented and identifies packaging omissions. C2f-C1 subsequently records implementation and successful CLI tests. C2g explicitly flags the README statement as stale. Later publication-readiness material records corrected package contents and the remaining registry-order/dependency restrictions.

**Disposition:** Chronology resolves the apparent contradiction: C2e describes the earlier state; C2f-C1 describes a later change; C2g records a stale documentation sentence. This does not establish current CLI behavior on the later D-15 local branch.

### F-BC-04 — Crates.io publication was never performed in the inspected history

**Severity:** High  
**Evidence:** C2e, C2f, C2g, crates publication readiness, final security/publication gate, final-readiness report.

The reports distinguish package-list/dry-run validation from an actual registry upload. `hpsi-format` had a successful dry-run at a specific historical state; `hpsi-ops` and `hpsi-cli` required dependency publication order or local validation aids. The reports repeatedly state that no upload, tag, release, or deployment occurred.

**Disposition:** Confirmed. No claim of actual crates.io publication is supported by the inspected artifacts. Publication authorization remains outside this workstream.

### F-BC-05 — Legal attribution improved, but company legal identity remains qualified

**Severity:** Medium  
**Evidence:** `2026-11-08-hpsi-authorship-attribution.md`, §§2, 6; C2g and publication readiness.

The authorship-attribution report records the full author name and updates package metadata. It also explicitly says the Filtra.AI legal name was not confirmed and the CNPJ was not independently verified; Filtra.AI is described as maintainer/supporter, not co-owner, with transfer/co-ownership requiring a separate written instrument.

**Disposition:** The later attribution report supersedes earlier use of only a first name for the author in its own later state. It does not establish corporate legal name verification, independent CNPJ verification, or an assignment/co-ownership instrument. Do not describe Filtra.AI as a legal co-owner based on these records.

### F-BC-06 — License policy and CI enforcement are later than the initial security gate

**Severity:** Medium  
**Evidence:** `2026-11-08-hpsi-final-security-publication-gate.md`; `2026-11-09-hpsi-license-policy-closure.md`; `2026-11-09-hpsi-fuzz-license-policy.md`; `2026-11-10-hpsi-ci-security-enforcement.md`; consolidated-history review, §8.

The November 8 gate records that audit/deny tools were not installed or fully configured at that moment and that license coverage was partial. Later reports document root and fuzz-specific policies, including a narrowly version-pinned NCSA exception for `libfuzzer-sys = 0.4.13`, negative controls, and a CI security job. The consolidated-history report's note says the missing CI enforcement finding was later addressed by commit `234ba1c`; the enforcement report records local gate and negative-control results but says a clean local runner was unavailable at that point. The final-readiness report later records successful GitHub Actions run `42921755945`.

**Disposition:** Chronological evolution resolves the earlier missing-policy/enforcement descriptions. The evidence supports that later policy files and CI integration were documented and that the final-readiness report records a successful remote workflow run. This review did not independently rerun those workflows or re-evaluate the advisories database.

### F-BC-07 — Fuzz workspace license policy has a deliberately bounded exception and recorded limitations

**Severity:** Medium  
**Evidence:** `2026-11-09-hpsi-fuzz-license-policy.md`, §§4–8; `2026-11-10-hpsi-ci-security-enforcement.md`.

The fuzz report describes the NCSA allowance as restricted to `libfuzzer-sys = 0.4.13`, with negative controls for a wrong crate name and wrong version. It records limitations involving the exact dependency graph seen by cargo-deny, the NCSA text/licensing interpretation, and Windows linking/execution. It states that no fuzzing was performed as part of the license-policy audit itself.

**Disposition:** The policy's narrow scope and the report's limitations must travel together. Do not summarize this as an unrestricted NCSA allow-list or as proof that every fuzz target is executable on every platform.

### F-BC-08 — Padding validation exists but is not wired into the v0.1 verification path described

**Severity:** High  
**Evidence:** `2026-11-08-hpsi-architecture-conformance-v01.md`, §4 notes and §6; `2026-11-10-hpsi-consolidated-history-review.md`, §6; final-readiness report, §12.

The architecture report says `verify_padding()` validates padding but is not called by `ModelReader::open`, `verify_all()`, or CLI `hpsi verify`. The consolidated review repeats the residual risk that nonzero padding may be accepted by `hpsi verify`.

**Disposition:** Confirmed as a historical code-review finding, not re-executed in this pass. It remains a material v0.1 verification limitation unless later code and tests demonstrate otherwise.

### F-BC-09 — v0.1 scope does not include runtime, decoders 2–6, multi-role metadata, or real-model quality claims

**Severity:** High  
**Evidence:** architecture conformance report §§4–7; final-readiness report §§12–13; phase4 archive reconciliation §§5, 10.

The architecture and readiness reports consistently describe RAW as the only emitted/decoded codec, no inference runtime, no decoders for codecs 2–6, no implemented mathematical directory/shared assets, and single-role metadata. The phase4 archive reconciliation explicitly rejects the remote Phase 4.7 claim that `user.tensor_roles` had been implemented: the described code/tests were not found in the examined code/history and the claim was marked not homologated.

**Disposition:** Confirmed. Do not represent `user.tensor_roles`, codecs 2–6, or a production inference runtime as implemented based on these reports.

### F-BC-10 — D-15AN/D-15AO findings remain inherited, not independently reproduced

**Severity:** High  
**Evidence:** D-15BB BB-13 through BB-25; D-15AZ evidence-bounded continuation.

D-15AN and D-15AO original bytes were not present in the inspected remote branches. Their reported sizes, digest fragments, verdicts, and line-level findings remain conversation-summary-derived. The reconstructed D-15AU documents are explicitly reconstructions and cannot validate those missing sources.

**Disposition:** Confirmed evidence limitation. The D-15AO fence, quote, backtick, and apostrophe findings remain inherited review targets, not findings independently reproduced by this pass.

### F-BC-11 — Original D-15AT and D-15AU are still unavailable

**Severity:** High  
**Evidence:** D-15AW, D-15AX, D-15AY, D-15AZ; D-15BA inventory; D-15BB matrix.

The expanded remote recovery search did not locate the original source bytes in the inspected GitHub branches or ChatGPT Library scope. The intake protocol is ready if originals surface later. Reconstruction artifacts are clearly labeled as reconstructions.

**Disposition:** Confirmed within the inspected scope only. This is not proof that no copy exists on the user's PC, backups, other devices, external drives, or uninspected storage.

## 4. Consolidated evidence-backed state

### 4.1 Historical HPSI Toolkit v0.1

The inspected reports support the following bounded historical description:

- v0.1 is a container/import/verification/audit toolkit, not an inference runtime.
- RAW (codec 1) is the only codec path described as implemented for emission/decoding.
- Codecs 2–6 are identifiers without decoders in the described v0.1 state.
- CLI `inspect` and `verify` do not decode payloads; verification checks structure/CRC32C as documented.
- Block layout is restricted to `layout = 0`.
- `user.tensor_roles` is not implemented; single-role metadata is the documented state.
- VQ/calibration evidence described in the historical reports is synthetic and does not establish real-model quality.
- Padding validation integration into the CLI verification path is a documented limitation.
- Fuzz campaign evidence is internally inconsistent across surviving reports and must retain the qualification in F-BC-02.
- The historical final-readiness approval is scoped to HEAD `a7f6006`, not the current D-15 work.

### 4.2 Current D-15 gate handoff

The latest project handoff state remains:

```text
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE
G1_STATUS: COMPLETE_WITH_RECORDED_DIVERGENCES
G2_G9: NOT_EXECUTED
R2: OPEN
R2A: OPEN
R2B: OPEN
R2C: OPEN
B3_6: BLOCKED
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
```

The historical v0.1 reports do not override these later D-15 gates.

## 5. Reconciliation of the mobile reconstruction chain

1. D-15AU and D-15AU-R1 are reconstructions, not originals.
2. D-15AV's bounded audit appropriately identifies the risk of promoting summary-derived findings to source-verified findings.
3. D-15AU-R1 corrects the provenance language; it does not independently validate the missing source artifacts.
4. D-15AW/D-15AX document bounded recovery attempts and their scope.
5. D-15AY defines an intake protocol for any future original source bytes.
6. D-15AZ formally authorizes evidence-bounded continuation while originals remain unavailable.
7. D-15BA inventories the surviving remote reports.
8. D-15BB decomposes 33 atomic claims and preserves the distinction between artifact-verified, inventory-recorded, inherited, reconstructed, and not-established claims.

The chain is internally coherent when the evidence labels are retained. It must not be described as successful recovery of D-15AT or D-15AU.

## 6. AZ-4 final disposition

**Documentary recovery and bounded continuation: CLOSED WITH RESTRICTIONS.**

Closed:
- remote search in the inspected scope;
- inventory of eight mobile artifacts and 21 older audit reports;
- claim decomposition;
- independent review of the surviving downstream documentary set;
- consolidation of confirmed, inherited, reconstructed, and unresolved claims;
- protocol for future intake if original bytes surface.

Not closed:
- recovery of original D-15AT/D-15AU;
- source-level reproduction of D-15AN/D-15AO findings;
- resolution of the fuzzing documentary contradiction;
- execution of D-15 technical gates G0/G2–G9/R2/R2A/R2B/R2C/B3_6;
- implementation, real-model validation, release, publication, deployment, merge, or production authorization.

## 7. Re-entry criteria

Reopen this documentary workstream only if one of the following occurs:

1. Original D-15AT or D-15AU bytes become available from a local machine, backup, external drive, other device, or another repository.
2. Original D-15AN or D-15AO bytes become available for direct reproduction of the inherited line-level findings.
3. A new authoritative artifact resolves the C2c versus final-readiness fuzzing discrepancy.
4. A later D-15 technical execution produces fresh, commit-bound evidence for a gate currently marked open or blocked.

For any original artifact received, follow D-15AY: preserve bytes unchanged, record provenance and size, calculate full SHA-256, identify duplicates/conflicts, and only then begin source-level review.

## 8. Explicit non-actions

- No code or manifest was changed.
- No tests, fuzz campaigns, builds, or benchmarks were executed in this continuation.
- No fixture was downloaded or synthesized.
- No secrets, credentials, or private data were accessed.
- No pull request was opened.
- No merge, tag, release, crates.io upload, deployment, or production operation occurred.
- `main` was not modified.

## 9. Final verdict

`PASS_WITH_RESTRICTIONS`

The documentary recovery task requested in this continuation is complete. The result is evidence-bounded and preserves all material limitations. It is not a declaration that the HPSI project is complete or production-ready.

**Next technical work, if separately authorized:** resume the D-15 technical gate plan from the actual current D-15 state, starting with the external G0 fixture blocker and without treating this documentary closure as permission to implement or release.
