# HPSI D-15BA — downstream evidence inventory and retrieval register

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Working branch:** `audit/d15av-mobile`  
**Reference branch:** `feat/hpsi-core-container`  
**Status:** `INVENTORY_COMPLETE_WITH_SCOPE_LIMITS`  
**Scope:** AZ-1 inventory; documentary/read-only review

## 1. Objective

Record the surviving remote documentary material relevant to evidence-bounded continuation after the original D-15AT and D-15AU files could not be recovered.

This inventory distinguishes:
- the eight artifacts in the mobile recovery branch;
- the 21 audit reports listed in `feat/hpsi-core-container/docs/audits`;
- the subset of older reports whose full contents were fetched and inspected during this pass;
- inherited D-15AN/D-15AO claims available only through prior conversation summaries.

Directory listing and blob identifiers establish the existence and identity of listed Git objects. They do not, by themselves, establish the truth of the contents of every listed report.

## 2. Mobile recovery branch inventory

All eight files below were fetched from `audit/d15av-mobile` during this pass. The SHA values are Git blob identifiers returned by GitHub, not SHA-256 file digests.

| Artifact | Lines returned | Git blob SHA | Evidence classification |
|---|---:|---|---|
| D-15AV continuity | 101 | `e1a4107799f22feefcb4328f3a41c4e8ff1928bb` | Artifact fetched and inspected |
| D-15AU reconstructed record | 260 | `2f63e9dadee0e6e9638f9d1a531ec9263e96c9aa` | Artifact fetched and inspected; explicitly reconstructed |
| D-15AV bounded reconstruction audit | 187 | `ce798ab3d1e32807c13caf644f33e6040c5d848d` | Artifact fetched and inspected |
| D-15AU-R1 corrected reconstruction | 245 | `a6743c2fb63a2f5f285b757604445f0cd451796a` | Artifact fetched and inspected; explicitly reconstructed |
| D-15AW recovery report | 154 | `cb23ef5bec0ba486183bfffd2bc27f108fe5b8f4` | Artifact fetched; earlier content review recorded |
| D-15AX expanded remote recovery | 76 | `0bf981d1bfd6dacf8799cac00ae5c03b54c3af17` | Artifact fetched and inspected |
| D-15AY source intake protocol | 164 | `e1cdf69c77d455d38f91d65bf3266cf28719c6d3` | Artifact fetched and inspected |
| D-15AZ evidence-bounded continuation | 143 | `8342d9c0c276ec4ca5c0f8a49d41bdcc7390f898` | Artifact fetched and inspected |

The reconstructed D-15AU and D-15AU-R1 remain derivatives of a prior executive summary. Fetching these files verifies the published reconstruction artifacts, not the missing original D-15AU.

## 3. Older audit branch inventory — 21 listed reports

The directory `docs/audits` on `feat/hpsi-core-container` returned 21 file entries. The following table records the names, sizes, and Git blob IDs exactly as returned by GitHub.

| # | File | Bytes | Git blob SHA |
|---:|---|---:|---|
| 1 | `2026-11-06-hpsi-etapa-c1-ci-licencas-fuzzing.md` | 12,906 | `53776d2c19f6849c368f7854bda8942ff7df4ab8` |
| 2 | `2026-11-06-hpsi-etapa-c2a-ci.md` | 7,336 | `38e86fae4475b53ae6d0aaac58d55d6225af3fa7` |
| 3 | `2026-11-06-hpsi-etapa-c2b-licenciamento.md` | 9,041 | `7ff7af1a8beb263bca8e1f3f8231663a1eca9e0d` |
| 4 | `2026-11-06-hpsi-etapa-c2c-fuzzing.md` | 7,720 | `50dba5f56dd62c8414b52dca2985c7c1a35292d1` |
| 5 | `2026-11-07-hpsi-etapa-c2d-validacao-integral.md` | 8,548 | `d02b045c05265caced705e40ae68b02aaa145487` |
| 6 | `2026-11-07-hpsi-etapa-c2e-empacotamento-distribuicao.md` | 12,624 | `8f54bf7aa82c43908e307bd7147682a386d0cab2` |
| 7 | `2026-11-07-hpsi-etapa-c2f-correcoes-distribuicao.md` | 9,791 | `2888aa42b3229a7e206e2cb70df8afdbf9f4857f` |
| 8 | `2026-11-08-hpsi-architecture-conformance-v01.md` | 20,543 | `b7deadec9b2f51650ea852bdecb16f19781a9d2a` |
| 9 | `2026-11-08-hpsi-authorship-attribution.md` | 4,877 | `7e64f004b710c78bb317ed85c78be0ac286f9bd2` |
| 10 | `2026-11-08-hpsi-crates-publication-readiness.md` | 9,852 | `f8c90c72d2cbee1a21ac8a9e2fd8ba49d5ceb73f` |
| 11 | `2026-11-08-hpsi-etapa-c2f-c1-cli-reconciliation.md` | 7,043 | `6f29fac7478bc91313b9746b63d85a0bdb3676b9` |
| 12 | `2026-11-08-hpsi-etapa-c2g-release-readiness.md` | 11,811 | `d4bd4bf62503e22d1f93de6fd3fdb5ace4a1456d` |
| 13 | `2026-11-08-hpsi-final-security-publication-gate.md` | 7,123 | `9ade3e8ea4a65113ac69acebf1d38c2b835676db` |
| 14 | `2026-11-08-hpsi-independent-review.md` | 9,826 | `b770094a2d3b8c874c622ba9592b590f157321a4` |
| 15 | `2026-11-08-hpsi-metadata-security-followup.md` | 6,580 | `107d4c1d6d92b665b3ffc409f370a713c32e713f` |
| 16 | `2026-11-09-hpsi-fuzz-license-policy.md` | 24,148 | `ac823878d68bff0b03180d7a7d3241cd24f9daa1` |
| 17 | `2026-11-09-hpsi-license-policy-closure.md` | 12,788 | `80aa4f242b84f99abd8001d48bb1ddf169f3399a` |
| 18 | `2026-11-10-hpsi-ci-security-enforcement.md` | 15,071 | `e784d4166eb45b64285632878b68a91840b93236` |
| 19 | `2026-11-10-hpsi-consolidated-history-review.md` | 24,950 | `e9ef0352f168a5f0dcefc29708ccd24d4ea762ce` |
| 20 | `2026-11-10-hpsi-final-readiness-report.md` | 15,954 | `3d6c217dda1689bc15013aad8a4fc7bdea63d39b` |
| 21 | `2026-11-10-hpsi-phase4-archive-reconciliation.md` | 13,347 | `2f8073f75c96112729039ed68f9e708474e125e6` |

The table is a remote directory inventory. Except where explicitly identified in Section 4, the full contents of each older report were not fetched and reviewed in this pass.

## 4. Older reports fetched and inspected in this pass

Six reports were fetched from `feat/hpsi-core-container` and their full contents were inspected:

| Report | Git blob SHA | Lines | Review note |
|---|---|---:|---|
| Architecture conformance v0.1 | `b7deadec9b2f51650ea852bdecb16f19781a9d2a` | 225 | Records v0.1 toolkit scope, implementation/validation distinctions, limitations and test counts for the stated historical HEAD |
| Final security/publication gate | `9ade3e8ea4a65113ac69acebf1d38c2b835676db` | 116 | Historical gate; records publication authorization/order and license-policy limitations at its own HEAD |
| Independent architecture review | `b770094a2d3b8c874c622ba9592b590f157321a4` | 116 | Confirms the architectural classification while recording precision limitations |
| Consolidated history review | `e9ef0352f168a5f0dcefc29708ccd24d4ea762ce` | 290 | Records historical commit review, gates, limitations and report inconsistencies |
| Final readiness report | `3d6c217dda1689bc15013aad8a4fc7bdea63d39b` | 261 | Reports approval for the specific historical state `a7f6006`, not for later local D-15 work |
| Phase 4 archive reconciliation | `2f8073f75c96112729039ed68f9e708474e125e6` | 168 | Documents reconstructed archive reports, a non-homologated Phase 4.7 claim and preservation limits |

### 4.1 Important historical scope distinction

The older reports describe a November 2026 state of the HPSI Toolkit v0.1. They are not direct evidence that later D-15 gates were completed.

The final-readiness report's `APROVADO` verdict is explicitly tied to its historical audited state `a7f6006`. Its scope notes that HPSI v0.1 is a toolkit, not an inference runtime; model-real validation, sustained fuzzing, merge, release, publication and deployment were not completed in that report's scope.

The current D-15 gate state recorded in the later project handoff remains separate and unchanged:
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

### 4.2 Historical inconsistency requiring careful reading

The Phase 4 archive reconciliation report states that the remote Phase 4.7 archive described a `user.tensor_roles` implementation that was not found in the code or history examined by that report, and explicitly records the claim as not homologated. The architecture and final-readiness reports also describe `user.tensor_roles` as not implemented in v0.1.

Therefore the archived Phase 4.7 description must not be used as proof that multi-role support exists in the implementation.

### 4.3 Historical test results are not current test results

The older reports contain test and CI results tied to specific historical HEADs and dates. They are evidence of what those reports say was tested then. They do not establish that tests were run against the current local working tree or current D-15 branch.

## 5. D-15AN and D-15AO evidence status

D-15AN and D-15AO are not among the eight mobile branch files listed in Section 2 or the 21 older reports listed in Section 3.

The current continuation has only the following inherited conversation metadata:

- D-15AN: previously reported as 18,490 bytes, with SHA-256 prefix `403DAC` and suffix `E1B0B`; complete digest unavailable here.
- D-15AO: previously reported as 24,739 bytes, 328 lines, with SHA-256 prefix `54C5A631` and suffix `DB9314`; complete digest unavailable here.

Those values are inherited summaries, not verified Git blob identities or full SHA-256 digests in this inventory. The specific D-15AO findings remain review targets until their underlying artifacts are available for direct inspection.

## 6. Evidence classification

| Class | Inventory result |
|---|---|
| Remote artifact existence and blob identity | Verified for 8 mobile files and 21 older audit directory entries |
| Full contents fetched and inspected | 8 mobile files; 6 selected older audit reports |
| Listed but not fully inspected in this pass | 15 older audit reports |
| D-15AU reconstruction identity | Verified as a reconstruction artifact; not original |
| D-15AU-R1 identity | Verified as a corrected reconstruction; not original |
| D-15AT original | Not recovered |
| D-15AU original | Not recovered |
| D-15AN / D-15AO full artifact bytes | Not available in this pass; inherited metadata only |

## 7. Limits

- No access to the user's Windows filesystem, local working tree, local stashes, backups, or external drives.
- A Git blob SHA is not the same thing as a SHA-256 digest of the file bytes.
- Directory listing does not validate report contents.
- Full-content review of six older reports does not imply full review of the remaining 15.
- Historical test results cannot be transferred to a later HEAD without a new execution.
- The original D-15AT and D-15AU remain unavailable and no reconstruction is promoted to original status.

## 8. AZ-1 disposition and next step

**AZ-1 result:** `REMOTE_EVIDENCE_INVENTORIED_WITH_EXPLICIT_REVIEW_COVERAGE`.

The inventory identifies 29 remote documentary artifacts in total across the two branches (8 mobile recovery artifacts and 21 older audit reports). Full content inspection in this pass covers the eight mobile artifacts and six selected older reports; the other 15 older reports remain listed but not content-reviewed.

**Next admissible step — AZ-2:** decompose inherited D-15AN/D-15AO and downstream conclusions into atomic claims, attach each claim to its actual evidence class and available artifact location, and label uninspected or summary-only claims as unverified. No source-level re-audit of D-15AT or D-15AU is implied.

No code, tests, fixtures, release, deployment, merge, or production authorization is performed or implied.
