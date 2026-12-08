# HPSI — D-15AV Mobile Continuity Record

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Base:** `51c95b7d6243f1ab8fea2ffc52b219735d0460a7` (`main`)  
**Status:** `CONTINUITY_ONLY — SOURCE ARTIFACTS NOT IMPORTED`

## 1. Purpose and scope

This document records the available handoff context for the D-15AV documentary follow-up while work is being continued from a mobile device.

It is a continuity record only. It is **not** D-15AV, does not replace D-15AT or D-15AU, and does not certify their complete contents. The local D-15AT and D-15AU artifacts were not present in the remote `main` branch when this record was prepared. The complete D-15AU file was not available to the operator; only the user's executive summary was available.

No source audit artifact has been reconstructed or represented as uploaded.

## 2. Evidence available from the handoff

### 2.1 D-15AT — reported local artifact

Reported path:

`docs/audits/2026-12-07-hpsi-d15at-d15ar-documentary-errata.md`

Reported metadata: 24,321 bytes, 453 lines, SHA-256 beginning `59990ECE` and ending `BD2843`. The complete digest was not available in the handoff summary and is therefore not reproduced here as a verified full hash.

The supplied D-15AT summary reports these conclusions:

- E4 remains valid in the reconstructed artifact; it closes the state block that is open before E4.
- The no-E4 variant leaves a fence opened at output line 222 unclosed at EOF and causes 11 state lines to be rendered as code.
- The corresponding 11 state lines are unprotected in the original D-15AL artifact and protected in the E4 variant.
- The line accounting is 223 preserved source lines plus 11 transformed/inserted lines, totaling 234, with mutually exclusive categories.
- The reconstruction reports 31 table lines in ranges 59–62, 143–148, 181–189, and 199–210; 20 titles and 172 body lines.
- DP-01 concerns the discrepancy between D-15AL line 129 and D-15AJ lines 283–284. The supplied summary says D-15AL was never Git-tracked and that `git log --all` returned zero commits; temporal provenance therefore was not established through Git history.
- The reported methodological correction is to parse Markdown fences with a strict sequential state machine, not by pairing fences or assuming parity.
- The reported D-15AR rationale for E4 needs correction: the operation is considered sound, but its stated block-opening line is misnumbered.

Reported D-15AT verdict: `DOCUMENTARY_ERRATA_COMPLETE_WITH_RESTRICTIONS`.

These are handoff-reported facts, not independently revalidated from the absent local artifact in this remote operation.

### 2.2 D-15AU — user-provided executive summary only

Reported local path:

`docs/audits/2026-12-07-hpsi-d15au-independent-d15at-audit.md`

The complete file was not available. The user-provided summary reports that D-15AU:

- Confirmed the core D-15AT conclusions about E4, the unclosed fence at output line 222 in the no-E4 variant, the 11 state lines, line accounting, table-line accounting, and DP-01.
- Recorded three low-severity narrative imprecisions:
  1. A search for `reproduz` was described in a way that did not sufficiently distinguish case sensitivity, inflection/morphology, and semantic classification.
  2. The qualifier `não corrigidas` was lost in a statement where it mattered.
  3. The table label `Transcrita` was misattributed; the actual labels were reported as `Verificada documentalmente` and `Não reproduzida`.
- Assigned verdict `PASS_WITH_RESTRICTIONS`.

The exact D-15AU wording, line numbers, evidence excerpts, and full digest are unavailable here. No exact correction locations or replacement quotations are asserted in this record.

## 3. D-15AV work boundary

A future D-15AV review may address only the three narrative imprecisions listed above, after the complete D-15AU artifact and relevant source passages have been made available.

Minimum evidence required before issuing a line-specific erratum:

1. The complete D-15AU file, with its exact bytes and SHA-256.
2. The relevant D-15AT passages and source table passages needed to validate each proposed correction.
3. Exact line-numbered excerpts for each finding.
4. A clear distinction between literal, case-insensitive, morphological, and manually classified semantic search results where applicable.
5. Preservation of the qualifier `não corrigidas` wherever it changes the meaning.
6. Verification of the literal table labels before attributing a label to any row.

Until those materials are available, do not fabricate line references, quotations, hashes, or claims of independent verification. Do not rewrite D-15AU or its predecessors.

## 4. Project gates carried forward

The latest supplied HPSI status remains:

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

This continuity operation does not change those gates and does not authorize implementation, testing, fixture acquisition, commits to the local working branch, release, publication, deployment, or merge.

## 5. Remote operation record

- Created branch `audit/d15av-mobile` from the exact `main` commit listed above.
- Intended scope: this single continuity document.
- No merge or pull request was created.
- No files on `main` were modified.
- No claim is made that the local D-15AT/D-15AU files have been transferred.

**Next admissible step:** provide the complete D-15AU artifact and its referenced source material, then perform a line-specific documentary review on a separate successor artifact.
