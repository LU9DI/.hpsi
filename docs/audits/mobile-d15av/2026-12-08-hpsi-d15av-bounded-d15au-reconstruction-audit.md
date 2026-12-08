# HPSI — D-15AV
## Bounded Documentary Audit of the Reconstructed D-15AU Record

**Date:** 2026-12-08  
**Branch:** `audit/d15av-mobile`  
**Audited artifact:** `docs/audits/mobile-d15av/2026-12-08-hpsi-d15au-reconstructed-record.md`  
**Audited blob SHA:** `2f63e9dadee0e6e9638f9d1a531ec9263e96c9aa`  
**Audit status:** `BOUNDED_REVIEW_COMPLETE_WITH_RESTRICTIONS`

> **Scope limitation:** This is an audit of the reconstructed D-15AU record as published on the audit branch. It is not an independent re-audit of the absent original D-15AT or original D-15AU. It does not establish the truth of source-level findings whose underlying artifacts were unavailable.

---

## 1. Objective

Evaluate whether the reconstructed D-15AU:

1. Clearly identifies itself as a reconstruction rather than the original artifact.
2. Preserves the findings and caveats present in the available owner-supplied executive summary.
3. Avoids presenting unavailable source evidence as independently reverified.
4. Provides a safe basis for future line-specific work without fabricating source references.

## 2. Evidence examined

The audit examined the exact GitHub blob identified above, fetched from branch `audit/d15av-mobile`.

The reconstruction contains 260 newline-delimited lines as fetched through the repository connector.

The following evidence was not available for this review:

- Original D-15AT complete file.
- Original D-15AU complete file and its original digest.
- Original D-15AL and D-15AJ complete source files.
- Original source table and complete excerpts underlying the label-attribution issue.
- Local Git history or working tree from the user's Windows machine.

Consequently, this audit validates the reconstruction's internal presentation and provenance discipline only. It cannot independently validate source-level claims about E4, Markdown fences, DP-01, or the source table.

## 3. Findings

### F-AV-01 — Reconstruction identity and limitations are disclosed

**Severity:** Informational  
**Result:** `PASS`

The reconstruction identifies its status as `RECONSTRUCTED_FROM_PRIOR_EXECUTIVE_SUMMARY` and explicitly states that it is not a byte-for-byte recovery.

It also discloses that exact original wording, line references, evidence excerpts, file size, and SHA-256 are unavailable.

The closing metadata repeats that the original byte identity, original digest, and exact original line references were not recovered.

**Assessment:** The disclosure is adequate to prevent the document from being mistaken for a verified copy of the original D-15AU, provided downstream reports preserve this notice.

### F-AV-02 — Confirmatory language overstates the evidence available to the reconstruction

**Severity:** Medium  
**Result:** `FINDING`

The reconstruction repeatedly uses the wording “The review confirmed” for source-level propositions, although the reconstruction notice says that only the prior executive summary and conversation context were available.

Relevant locations in the reconstructed file:

| Line | Wording |
|---:|---|
| 43 | “The review confirmed the central D-15AT conclusion…” |
| 63 | “The review confirmed that the corresponding state lines…” |
| 83 | “The review confirmed the arithmetic…” |
| 89 | “The review confirmed that the reconstruction captures 31 table lines…” |
| 106 | “The review confirmed the existence of the discrepancy…” |

The record available to this bounded audit supports the statement that the owner-supplied summary *reported* those confirmations. It does not provide the original evidence needed for this auditor to independently confirm the underlying source facts.

**Required correction:** Replace source-level formulations such as “The review confirmed” with appropriately attributed wording, for example:

- “The owner-supplied D-15AU summary reports that…”
- “According to the available D-15AU executive summary…”
- “This reconstruction carries forward the reported conclusion that…”

Do not change the reported technical result merely to address this provenance issue.

### F-AV-03 — The D-15AS conclusion is rejected more strongly than the available evidence permits

**Severity:** Low  
**Result:** `FINDING`

At line 47, the reconstruction states:

“The D-15AS conclusion that E4 was unnecessary is therefore not supported by the reconstructed state described in D-15AT.”

This conclusion is consistent with the D-15AT handoff summary, but the D-15AT artifact itself was not available for this audit.

**Required correction:** Attribute the conclusion to the available record, for example:

“According to the D-15AT/D-15AU findings carried forward in the available summary, the no-E4 reconstruction leaves an unclosed fence; on that reported basis, D-15AS's no-E4 conclusion is disputed.”

This preserves the substantive disagreement while making its evidentiary basis explicit.

### F-AV-04 — The three narrative issues are represented without fabricated source line numbers

**Severity:** Informational  
**Result:** `PASS`

The reconstruction records the three reported low-severity issues:

1. Search terminology around `reproduz`, distinguishing literal case-sensitive matches, case-insensitive matches, morphological variants, and manually classified semantic matches.
2. Preservation of the qualifier `não corrigidas`.
3. Correct attribution of the labels `Verificada documentalmente` and `Não reproduzida`, without attributing `Transcrita` to those rows absent source support.

It explicitly marks exact original D-15AT line references as unavailable.

**Assessment:** This is an appropriate reconstruction practice. The three items are recorded as reported findings, not as line-specific corrections already applied to D-15AT.

### F-AV-05 — Numerical and source-level statements remain unverified by this bounded audit

**Severity:** Low  
**Result:** `RESTRICTION`

The reconstruction carries forward figures and claims including:

- 223 preserved source lines plus 11 transformed/inserted lines, totaling 234.
- 31 table lines in the four stated ranges.
- 20 titles and 172 body lines.
- The DP-01 text discrepancy between D-15AL line 129 and D-15AJ lines 283–284.
- The claim that D-15AL was not Git-tracked and that the relevant `git log --all` query returned zero commits.

The arithmetic `223 + 11 = 234` is correct. However, arithmetic correctness does not independently establish that the underlying line classifications are complete or mutually exclusive. Likewise, the reported table ranges and DP-01 provenance claims require the missing source artifacts and local Git evidence for independent verification.

**Required treatment:** Retain these statements as reported findings, not as independently reproduced facts. Do not remove the numerical record, but preserve its provenance qualifier.

## 4. Required documentary remediation

The reconstructed D-15AU should receive a narrowly scoped follow-up revision, preserving the current file unchanged as its predecessor.

The successor should:

1. Replace unqualified “The review confirmed” formulations with attribution to the owner-supplied summary where source evidence was not re-examined.
2. Qualify the rejection of D-15AS as a conclusion carried forward from the reported D-15AT/D-15AU evidence.
3. Keep all three narrative findings and their explicit “exact original line reference unavailable” notices.
4. Preserve the reconstruction notice, verdict as reported, and missing-original-hash disclaimer.
5. Avoid changing HPSI project gates.

No correction to the original D-15AT is authorized or claimed by this report.

## 5. Verdict

`BOUNDED_REVIEW_COMPLETE_WITH_RESTRICTIONS`

The reconstructed D-15AU is suitably labeled as a reconstruction and preserves the known summary findings. However, several sentences use confirmatory language that exceeds the evidence available to the reconstruction itself.

The required remediation is documentary and epistemic: improve attribution and evidence qualifiers without inventing new source facts.

This verdict is not equivalent to `PASS` for the original D-15AT or original D-15AU.

## 6. Gate status

The audit branch operation does not change the previously reported HPSI gates:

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

No implementation, tests, fixture download, release, publication, deployment, merge, or production authorization is performed or implied.

## 7. Remote operation boundary

This report is intended to be committed as a new file on `audit/d15av-mobile`.

- Do not modify `main`.
- Do not overwrite the reconstructed D-15AU predecessor.
- Do not modify D-15AT or any earlier audit.
- Do not create a merge or pull request unless separately authorized.
- Keep the original local working branch and its untracked artifacts untouched.

**Final status:** `BOUNDED_REVIEW_COMPLETE_WITH_RESTRICTIONS`  
**Original D-15AU recovered:** `NO`  
**Original D-15AT independently re-audited:** `NO`  
**Source-level claims independently reproduced:** `NO`  
**Production implementation authorized:** `NO`
