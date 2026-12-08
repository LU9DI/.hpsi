# HPSI — D-15AU
## Independent Audit of D-15AT

**Date:** 2026-12-07  
**Artifact status:** `RECONSTRUCTED_FROM_PRIOR_EXECUTIVE_SUMMARY`  
**Audit verdict:** `PASS_WITH_RESTRICTIONS`  
**Audited artifact:** `docs/audits/2026-12-07-hpsi-d15at-d15ar-documentary-errata.md`

> **Reconstruction notice:** This document reconstructs the available D-15AU audit record from the executive summary supplied by the project owner and the preserved conversation context. It is not a byte-for-byte recovery of the original D-15AU. Exact original wording, line references, evidence excerpts, file size, and SHA-256 are unavailable and are intentionally not fabricated.

---

## 1. Purpose and scope

D-15AU independently reviewed the documentary conclusions reported by D-15AT, with particular attention to:

1. The validity and role of correction E4.
2. The Markdown fence state in the reconstructed artifact with and without E4.
3. The protection of the eleven state lines.
4. The line-accounting reconciliation.
5. The table reconstruction and accounting.
6. The documentary provenance issue DP-01.
7. The precision of the narrative descriptions and labels used by D-15AT.

The review was documentary. It did not authorize implementation, production changes, fixture acquisition, or changes to the HPSI physical format.

## 2. Executive conclusion

**Verdict: `PASS_WITH_RESTRICTIONS`.**

The available D-15AU summary reports that the central technical conclusions of D-15AT were confirmed.

Three low-severity narrative imprecisions were identified. They affect the precision of the written explanation and attribution, but the available summary does not indicate that they invalidate the central technical conclusions.

The exact original evidence excerpts and line-level references are not recoverable from the available record. Consequently, this reconstruction does not claim to reproduce the original audit's complete evidentiary apparatus.

## 3. Findings confirmed

### F-AU-01 — E4 remains valid

**Result:** `CONFIRMED`

The review confirmed the central D-15AT conclusion that E4 remains valid in the reconstructed artifact.

E4 closes the Markdown code-fence block that is open before the correction is applied. The relevant block state must be evaluated in the transformed artifact, not inferred from the fence numbering in the original source.

The D-15AS conclusion that E4 was unnecessary is therefore not supported by the reconstructed state described in D-15AT.

### F-AU-02 — The no-E4 variant leaves an unclosed fence

**Result:** `CONFIRMED`

Without E4, the reconstructed artifact has a code fence opened at output line 222 that remains open at end of file.

As a consequence, eleven subsequent state lines are interpreted as code content rather than ordinary Markdown text.

This confirms the practical significance of E4: removing it changes the rendering and protection of the state section.

### F-AU-03 — Original state lines are not protected

**Result:** `CONFIRMED`

The review confirmed that the corresponding state lines at original D-15AL lines 217–227 are outside a properly protective fenced block in the original artifact.

The E4-corrected reconstruction protects the eleven state lines. The no-E4 reconstruction does not preserve their intended Markdown presentation.

The distinction between the original artifact and the corrected reconstruction must remain explicit in any later report.

### F-AU-04 — Line accounting is consistent

**Result:** `CONFIRMED`

The reported accounting is:

| Category | Lines |
|---|---:|
| Preserved source lines | 223 |
| Transformed or inserted lines | 11 |
| Total reconstructed lines | 234 |

The categories are mutually exclusive in the reported accounting.

The review confirmed the arithmetic and the stated classification. This confirmation should not be interpreted as an independent byte-level reproduction of the source artifact in this reconstructed document.

### F-AU-05 — Table reconstruction captures 31 lines

**Result:** `CONFIRMED`

The review confirmed that the reconstruction captures 31 table lines, rather than zero.

The reported ranges are:

- Lines 59–62
- Lines 143–148
- Lines 181–189
- Lines 199–210

The reported reconstruction also identifies 20 titles and 172 body lines.

These figures are carried forward from the D-15AT/D-15AU handoff summary. The complete original table excerpts are not available in this reconstruction.

### F-AU-06 — DP-01 is a real documentary discrepancy

**Result:** `CONFIRMED`

The review confirmed the existence of the discrepancy identified as DP-01:

- D-15AL line 129 ends with the text `da fixture.`
- D-15AJ lines 283–284 contain continuation material beyond that ending.

The available record reports that D-15AL was never Git-tracked and that `git log --all` returned zero commits for the relevant history.

Accordingly, Git history does not establish the temporal provenance of the divergent text.

The existence of the discrepancy is distinct from the ability to establish when or how the divergent text was introduced.

---

## 4. Low-severity narrative imprecisions

The available D-15AU summary records three low-severity issues in the narrative presentation of D-15AT.

### F-AU-N01 — Search wording around `reproduz`

**Severity:** Low  
**Classification:** Narrative precision

A search for the term `reproduz` was described in a way that did not sufficiently distinguish different classes of matches.

A rigorous description should distinguish:

1. Exact, case-sensitive literal matches.
2. Case-insensitive literal matches.
3. Morphological or inflectional variants.
4. Semantic matches classified manually.

These categories are not interchangeable. A literal search result does not establish the absence of morphological or semantic variants, and a semantic classification should not be represented as a direct literal match.

**Required correction:** Describe the search method and the classification criteria explicitly. Do not claim that one search mode exhaustively covers the others.

Exact original D-15AT line reference: unavailable in the reconstructed record.

### F-AU-N02 — Loss of the qualifier `não corrigidas`

**Severity:** Low  
**Classification:** Meaning-preservation issue

The D-15AU summary reports that the qualifier `não corrigidas` was lost in a narrative statement where it was necessary to preserve the intended meaning.

Removing this qualifier changes the scope of the statement: a reference to divergences that remain uncorrected must not be rewritten as if it referred to all divergences or to divergences already corrected.

**Required correction:** Restore `não corrigidas` wherever the statement is specifically about unresolved divergences. Preserve the distinction between:

- Divergences reproduced or documented.
- Divergences corrected.
- Divergences not corrected.
- Divergences whose status remains unresolved.

Exact original D-15AT line reference: unavailable in the reconstructed record.

### F-AU-N03 — Misattribution of the table label `Transcrita`

**Severity:** Low  
**Classification:** Documentary attribution

The D-15AU summary reports that the label `Transcrita` was incorrectly attributed to table rows.

The actual labels reported in the source are:

- `Verificada documentalmente`
- `Não reproduzida`

The label `Transcrita` must not be attributed to those rows unless the underlying source explicitly uses that wording.

**Required correction:** Reproduce the literal labels exactly and preserve their association with the correct rows. Do not substitute a descriptive interpretation for the source's actual label.

Exact original D-15AT line reference: unavailable in the reconstructed record.

---

## 5. Overall assessment

The available D-15AU record supports the following assessment:

| Review area | Reconstructed assessment |
|---|---|
| E4 validity | Confirmed |
| No-E4 fence state | Confirmed |
| Eleven state lines | Confirmed |
| Original lines 217–227 protection issue | Confirmed |
| 223 + 11 = 234 accounting | Confirmed |
| 31 table lines | Confirmed |
| DP-01 discrepancy | Confirmed |
| Search terminology | Low-severity imprecision |
| Qualifier `não corrigidas` | Low-severity imprecision |
| Table label attribution | Low-severity imprecision |

The three narrative imprecisions do not, according to the available summary, overturn the core technical findings.

**Final verdict: `PASS_WITH_RESTRICTIONS`.**

The restrictions arise from the narrative imprecisions and from the limits of the evidence recoverable for this reconstruction.

## 6. Evidence and provenance limitations

The following information is not available in the recovered record:

- The complete original D-15AU file bytes.
- Its original full SHA-256.
- Its original exact byte count and line count.
- Exact line references for F-AU-N01, F-AU-N02, and F-AU-N03.
- The original quoted excerpts supporting each finding.
- The full source passages used to verify the table labels.
- The original audit's complete methodology and any additional findings not included in the executive summary.

No missing evidence has been synthesized or represented as recovered.

This reconstructed document must not be used as proof that the original D-15AU file had a particular hash, exact line count, or exact wording.

## 7. Relationship to subsequent work

D-15AV may use the three narrative issues recorded here as review targets, but should not treat this reconstruction as a substitute for the original D-15AU evidence.

Before issuing line-specific errata, the reviewer should obtain:

1. The complete D-15AT artifact.
2. The complete D-15AU artifact, if it becomes available.
3. The relevant D-15AL and D-15AJ source passages.
4. Exact line-numbered excerpts for each correction.
5. A fresh sequential Markdown fence-state analysis where fence behavior is discussed.
6. Literal verification of the table labels.

The reconstruction does not authorize modification of D-15AU or any predecessor.

## 8. HPSI project gates carried forward

The project status remains unchanged:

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

No implementation, test execution, fixture download, release, publication, deployment, merge, or production authorization is implied by this reconstructed audit.

---

**Document status:** `RECONSTRUCTION — NOT ORIGINAL`  
**Reconstructed verdict:** `PASS_WITH_RESTRICTIONS`  
**Original D-15AU byte identity:** `NOT ESTABLISHED`  
**Original D-15AU SHA-256:** `NOT RECOVERED`  
**Exact original line references:** `NOT RECOVERED`
