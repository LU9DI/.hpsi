# HPSI D-15AZ — source-unavailable continuation and evidence-bounded audit basis

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Status:** `BOUNDED_CONTINUATION_AUTHORIZED — ORIGINAL_SOURCES_UNAVAILABLE`  
**Scope:** Documentary analysis only; no implementation authorization

## 1. Decision

The original byte sequences for D-15AT and D-15AU have not been recovered in the inspected remote sources, and the user has confirmed that they do not have the files available to provide.

The workflow therefore adopts an evidence-bounded continuation. It will not make further progress conditional on obtaining those exact originals. Instead, it will assess surviving downstream records and clearly attribute each claim to its actual evidence class.

This is a change in audit basis, not a declaration that the missing originals were recovered.

## 2. Hard boundary

The following distinctions are mandatory:

- **Original-source verified:** the exact original bytes are available and inspected. This status is currently unavailable for D-15AT and D-15AU.
- **Artifact verified:** a surviving downstream artifact is available and its own bytes, structure, or contents have been inspected.
- **Inherited report:** a prior result is present only as a summary or statement in the conversation/history; the underlying artifact has not been independently inspected in this continuation.
- **Reconstructed:** content was recreated from surviving descriptions or summaries. It is not an original and cannot establish what the original said.
- **Unknown / not established:** evidence is insufficient to support a conclusion.

No inherited or reconstructed statement may be silently promoted to original-source verified.

## 3. Evidence register at the decision point

| Evidence ID | Item | Available basis | Evidence class | Permitted use |
|---|---|---|---|---|
| AZ-E01 | D-15AT reported source metadata | Prior report in conversation: 24,321 bytes; SHA-256 prefix `59990ECE`, suffix `BD2843`; complete digest unavailable | Inherited report | Identify a historical claim only; cannot verify a candidate |
| AZ-E02 | D-15AU reported verdict | Prior summary reports `PASS_WITH_RESTRICTIONS`; original bytes unavailable | Inherited report | Preserve attributed historical status; not a fresh audit finding |
| AZ-E03 | D-15AU reconstruction | Recreated from surviving summaries | Reconstructed | Context and navigation only; not source evidence |
| AZ-E04 | D-15AU-R1 | Corrected reconstruction, still summary-derived | Reconstructed | Context and navigation only; not source evidence |
| AZ-E05 | D-15AW | Recovery report, recorded as a surviving branch artifact | Artifact verified by prior remote fetch in this workflow | Support the bounded statement about the recorded recovery attempt |
| AZ-E06 | D-15AX | Expanded remote recovery report; fetched and inspected in this workflow; blob SHA `0bf981d1bfd6dacf8799cac00ae5c03b54c3af17` | Artifact verified | Support the stated scope and limitations of the remote search |
| AZ-E07 | D-15AY | Intake/integrity protocol; fetched and inspected in this workflow; blob SHA `e1cdf69c77d455d38f91d65bf3266cf28719c6d3` | Artifact verified | Govern any future source intake |
| AZ-E08 | D-15AN | Prior conversation summary reports 18,490 bytes, SHA prefix `403DAC`, suffix `E1B0B`, and fixes F-AM-01/02/03/04 | Inherited report | Identify a reported downstream artifact; no source-level revalidation here |
| AZ-E09 | D-15AO | Prior conversation summary reports 24,739 bytes, 328 lines, SHA prefix `54C5A631`, suffix `DB9314`, verdict `PASS_WITH_RESTRICTIONS` | Inherited report | Preserve reported findings with attribution; not a fresh reinspection here |
| AZ-E10 | D-15AO finding F-AO-01 | Summary records an error in D-15AN §4.2.4 concerning D-15AL fences; 10 fences and malformed code-block rendering were reported | Inherited report | Carry forward as a review target; do not claim independent reproduction |
| AZ-E11 | D-15AO findings F-AO-02/03/04 | Summary records quote/backtick/apostrophe transcription issues | Inherited report | Carry forward as review targets; do not claim independent reproduction |

This register is intentionally conservative. It does not infer missing D-15AT/D-15AU contents from later documents.

## 4. What can be audited without D-15AT and D-15AU

The following work remains valid:

1. Inspect surviving downstream artifacts that are actually available in GitHub or supplied in the conversation.
2. Verify each surviving artifact's exact bytes, blob identity, line structure, and internal consistency.
3. Build a claim-to-evidence matrix for every inherited assertion.
4. Re-evaluate later reports against their own available source artifacts, not against unavailable originals.
5. Identify contradictions, unsupported claims, and provenance gaps.
6. Issue new errata or bounded findings that cite the exact surviving evidence used.
7. Preserve unresolved questions as unresolved rather than filling them by inference.

The following work is not valid without the missing originals:

- claiming a fresh independent audit of D-15AT or D-15AU;
- certifying the historical D-15AU verdict from its original source;
- asserting that a reconstruction is byte-identical or textually identical to the original;
- using the incomplete D-15AT digest fragment as a complete integrity check;
- claiming that missing formatting, quotations, sections, or wording have been restored exactly.

## 5. Continuation sequence

### AZ-1 — Evidence inventory

Enumerate every downstream artifact currently available in the remote audit branch and every relevant report described in surviving conversation records. For each, record its exact retrieval source, hash if available, and evidence class.

### AZ-2 — Claim decomposition

Split each inherited conclusion into atomic claims. For each claim, record:

- claim identifier;
- exact proposition;
- originating report;
- evidence class;
- supporting artifact and location, if available;
- whether independently reproducible;
- confidence/status;
- missing evidence required to upgrade the claim.

### AZ-3 — Independent downstream review

Review available downstream artifacts one at a time. Do not use an unavailable predecessor as the sole basis for a finding. Distinguish internal consistency review from historical-source verification.

### AZ-4 — Consolidated disposition

Publish a consolidated status report with separate outcomes for:
- verified downstream facts;
- inherited but unverified historical claims;
- reconstructed material;
- contradictions or errata;
- unresolved questions;
- gates that remain blocked.

### AZ-5 — Re-entry if originals later surface

If an original copy is found later, ingest it under D-15AY and open a source-level review as a new work item. This does not invalidate the bounded work already completed; it adds a stronger evidence tier.

## 6. Project gates remain unchanged

The evidence-bounded continuation does not alter any implementation or execution gate. The last recorded project status remains:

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

No tests, fixture download, production implementation, release, deployment, merge, or remote operation against `main` is authorized by this document.

## 7. Acceptance criteria for this workaround

This workaround is successful when:

- every material conclusion is traceable to an evidence ID;
- no reconstructed or inherited claim is mislabeled as source-verified;
- surviving artifacts are inspected directly wherever available;
- contradictions are recorded rather than reconciled by guesswork;
- the final disposition can state exactly what is known, what is not known, and why.

## 8. Final disposition

**Decision:** `PROCEED_WITH_EVIDENCE_BOUNDED_DOCUMENTARY_AUDIT`.

**Original D-15AT/D-15AU status:** `NOT_RECOVERED — NOT_REQUIRED_TO_CONTINUE_BOUNDED_REVIEW`.

**Historical source-level verification:** `UNAVAILABLE`.

**Implementation authorization:** `NOT_GRANTED`.

The project may continue its documentary review using surviving downstream evidence. It must not represent that work as recovery or re-audit of the missing original files.
