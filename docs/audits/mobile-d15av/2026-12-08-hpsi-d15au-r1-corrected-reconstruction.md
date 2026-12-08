# HPSI — D-15AU-R1
## Corrected Reconstruction of the D-15AU Audit Record

**Date:** 2026-12-08  
**Artifact status:** `CORRECTED_RECONSTRUCTION_FROM_PRIOR_EXECUTIVE_SUMMARY`  
**Predecessor:** `docs/audits/mobile-d15av/2026-12-08-hpsi-d15au-reconstructed-record.md`  
**Predecessor blob SHA:** `2f63e9dadee0e6e9638f9d1a531ec9263e96c9aa`  
**D-15AV review:** `BOUNDED_REVIEW_COMPLETE_WITH_RESTRICTIONS`  
**Reported D-15AU verdict:** `PASS_WITH_RESTRICTIONS`

> **Critical provenance notice:** This is a corrected reconstruction of the *available summary record*, not recovery or reproduction of the original D-15AU file. The original D-15AU bytes, full SHA-256, exact line count, exact wording, evidence excerpts, and line references remain unavailable. No source-level finding below is independently reverified by this document. Findings are attributed to the owner-supplied executive summary and preserved handoff context.

---

## 1. Purpose and correction boundary

This successor addresses the bounded D-15AV review findings without modifying or replacing its predecessor.

The corrections are limited to evidence attribution and epistemic precision:

1. Replace wording that could imply fresh independent verification with explicit attribution to the available D-15AU executive summary.
2. Qualify the disagreement with D-15AS as a conclusion carried forward from the reported D-15AT/D-15AU evidence.
3. Retain the three low-severity narrative issues and their unavailable-line-reference notices.
4. Preserve reported numerical and source-level findings without presenting them as independently reproduced facts.
5. Preserve the reconstruction and missing-original-hash disclaimers.

This document does not issue line-specific errata against the absent original D-15AT or D-15AU.

## 2. Executive record

The owner-supplied D-15AU summary reports an audit verdict of `PASS_WITH_RESTRICTIONS`.

According to that summary, D-15AU reported the core D-15AT conclusions concerning E4, Markdown fence state, the eleven state lines, line accounting, table accounting, and DP-01 as confirmed. The same summary records three low-severity narrative imprecisions.

Because the original audit files and underlying source excerpts were not available for this reconstruction, the statements in this section are records of what the supplied summary reports. They are not fresh confirmations by D-15AU-R1.

## 3. Findings carried forward from the supplied summary

### F-AU-01 — E4 validity

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The supplied summary reports that D-15AU considered E4 valid in the reconstructed artifact because E4 closes a Markdown code-fence block that was open before the correction.

The same handoff reports that D-15AS had concluded that E4 was unnecessary. On the reported D-15AT/D-15AU basis, that no-E4 conclusion is disputed: the supplied summary says the no-E4 variant leaves an unclosed fence. This is an attributed disagreement, not an independent re-audit of D-15AS or D-15AT.

### F-AU-02 — No-E4 fence state

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The supplied summary reports that, without E4, a fence opened at reconstructed output line 222 remains open at end of file and causes eleven subsequent state lines to be interpreted as code.

The exact original source and transformed output were not available to this reconstruction. The line number and rendering result are therefore carried forward as reported findings.

### F-AU-03 — Protection of the state lines

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The supplied summary reports that original D-15AL lines 217–227 are outside a properly protective fenced block and that the E4-corrected reconstruction protects the eleven state lines.

This document preserves the distinction between the reported original-artifact condition and the reported corrected reconstruction. Neither condition was independently reproduced here.

### F-AU-04 — Line accounting

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The reported accounting is:

| Category | Reported lines |
|---|---:|
| Preserved source lines | 223 |
| Transformed or inserted lines | 11 |
| Total reconstructed lines | 234 |

The arithmetic is correct: 223 + 11 = 234. However, arithmetic correctness alone does not establish that the source-line classifications are complete or mutually exclusive. Those classifications remain reported claims pending access to the original artifacts.

### F-AU-05 — Table reconstruction

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The supplied summary reports 31 table lines in these ranges:

- Lines 59–62
- Lines 143–148
- Lines 181–189
- Lines 199–210

It also reports 20 titles and 172 body lines.

The original table, row excerpts, and complete source artifact were not available. The counts and ranges are retained as reported, not independently reproduced.

### F-AU-06 — DP-01 documentary discrepancy

**Reported result in the supplied D-15AU summary:** `CONFIRMED`

The supplied summary reports this discrepancy:

- D-15AL line 129 ends with `da fixture.`.
- D-15AJ lines 283–284 contain continuation material beyond that ending.

The handoff further reports that D-15AL was not Git-tracked and that the relevant `git log --all` query returned zero commits. On that reported basis, Git history did not establish the temporal provenance of the divergent text.

The original files and local Git repository were not available to this reconstruction. The text comparison and Git-history claim have not been independently reproduced here.

---

## 4. Low-severity narrative imprecisions carried forward

The supplied D-15AU summary records three low-severity issues. Their exact original D-15AT line references and supporting excerpts remain unavailable.

### F-AU-N01 — Search terminology around `reproduz`

**Reported severity:** Low  
**Classification:** Narrative precision

The supplied summary reports that a search for `reproduz` was described without adequately distinguishing:

1. Exact, case-sensitive literal matches.
2. Case-insensitive literal matches.
3. Morphological or inflectional variants.
4. Manually classified semantic matches.

These categories must not be conflated. A literal search does not, by itself, establish the absence of morphological or semantic variants. A semantic classification should not be described as a literal search result.

**Correction principle for any future source erratum:** State the search mode and classification criteria explicitly. Do not claim that one search mode exhaustively covers the others.

**Exact original D-15AT line reference:** `NOT AVAILABLE`  
**Original supporting excerpt:** `NOT AVAILABLE`

### F-AU-N02 — Preservation of the qualifier `não corrigidas`

**Reported severity:** Low  
**Classification:** Meaning preservation

The supplied summary reports that the qualifier `não corrigidas` was omitted from a statement where it was necessary to preserve the intended meaning.

The qualifier distinguishes divergences that remain uncorrected from divergences that may already have been corrected or whose status is otherwise unresolved.

**Correction principle for any future source erratum:** Restore `não corrigidas` only where the source context establishes that the statement concerns divergences that remain uncorrected. Preserve these distinct statuses:

- Documented or reproduced divergences.
- Corrected divergences.
- Uncorrected divergences.
- Divergences with unresolved status.

**Exact original D-15AT line reference:** `NOT AVAILABLE`  
**Original supporting excerpt:** `NOT AVAILABLE`

### F-AU-N03 — Attribution of the table label `Transcrita`

**Reported severity:** Low  
**Classification:** Documentary attribution

The supplied summary reports that `Transcrita` was incorrectly attributed as a table label. The labels reported as appearing in the source are:

- `Verificada documentalmente`
- `Não reproduzida`

**Correction principle for any future source erratum:** Verify the literal source labels and their row associations before quoting them. Do not attribute `Transcrita` to a row unless the underlying source explicitly contains that label.

**Exact original D-15AT line reference:** `NOT AVAILABLE`  
**Original supporting excerpt:** `NOT AVAILABLE`

---

## 5. Consolidated status of carried-forward claims

| Area | Status in this reconstruction |
|---|---|
| E4 validity | Reported by supplied summary as confirmed |
| No-E4 fence opened at output line 222 | Reported by supplied summary as confirmed |
| Eleven state lines | Reported by supplied summary as confirmed |
| D-15AL lines 217–227 protection issue | Reported by supplied summary as confirmed |
| 223 + 11 = 234 | Arithmetic verified; source classification not independently verified |
| 31 table lines and stated ranges | Reported; not independently reproduced |
| 20 titles and 172 body lines | Reported; not independently reproduced |
| DP-01 text discrepancy | Reported; source comparison not independently reproduced |
| DP-01 Git provenance | Reported; local Git history not independently inspected |
| Three narrative imprecisions | Reported by supplied summary; exact source lines unavailable |

The reported D-15AU verdict remains `PASS_WITH_RESTRICTIONS` as a historical summary value. D-15AU-R1 does not independently reissue that verdict for the absent original audit.

## 6. Evidence and provenance limitations

The following remain unavailable:

- Complete original D-15AU file bytes.
- Original D-15AU full SHA-256, byte count, and exact line count.
- Complete original D-15AT file bytes and exact source excerpts.
- Complete original D-15AL and D-15AJ source files.
- Original table excerpts supporting the reported labels and counts.
- Exact line references for the three narrative imprecisions.
- Original local Git history needed to reproduce DP-01 provenance claims.
- Original D-15AU methodology and any findings omitted from the supplied executive summary.

No missing evidence has been synthesized. No hash, quotation, line number, or source excerpt is represented as recovered.

## 7. Preconditions for a source-level successor

Before issuing line-specific errata or claiming independent verification, obtain:

1. The complete original D-15AT artifact.
2. The complete original D-15AU artifact, if available.
3. The relevant D-15AL and D-15AJ source passages.
4. Exact line-numbered excerpts for each proposed correction.
5. A sequential Markdown fence-state analysis of the exact source and transformed outputs.
6. Literal verification of the table labels and their row associations.
7. The relevant local Git evidence for any temporal-provenance conclusion.

If these materials remain unavailable, subsequent work must remain explicitly bounded to reconstruction review.

## 8. HPSI project gates carried forward

The project status is unchanged:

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

No implementation, test execution, fixture download, release, deployment, merge, or production authorization is performed or implied by this document.

---

## 9. Final record

**Document status:** `CORRECTED RECONSTRUCTION — NOT ORIGINAL`  
**D-15AV remediation:** `ATTRIBUTION_AND_PROVENANCE_LANGUAGE_CORRECTED`  
**Original D-15AU recovered:** `NO`  
**Original D-15AU byte identity:** `NOT ESTABLISHED`  
**Original D-15AU SHA-256:** `NOT RECOVERED`  
**Original D-15AT independently re-audited:** `NO`  
**Source-level claims independently reproduced:** `NO`  
**Exact original line references:** `NOT RECOVERED`  
**Production implementation authorized:** `NO`

**Predecessor preservation:** The reconstructed D-15AU and D-15AV review files remain unchanged. This document is an additional successor artifact only.
