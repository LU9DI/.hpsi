# HPSI D-15BB — atomic claim-to-evidence matrix for bounded continuation

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Predecessor:** D-15BA downstream evidence inventory  
**Status:** `CLAIM_DECOMPOSITION_COMPLETE — SOURCE_LEVEL_REPRODUCTION_PENDING`  
**Scope:** AZ-2; documentary evidence classification only

## 1. Purpose

Decompose the material inherited claims from the D-15AN/D-15AO handoff and the mobile reconstruction chain into atomic propositions. Each proposition is assigned an evidence class and a permitted conclusion.

This matrix does not re-audit missing D-15AT/D-15AU originals. It distinguishes verification that a surviving report contains a statement from verification that the statement is true of an unavailable source artifact.

## 2. Evidence classes

| Code | Meaning |
|---|---|
| `AV` | Artifact-verified: the cited surviving artifact was fetched and its relevant content directly inspected |
| `IR` | Inventory-recorded: GitHub directory listing or blob identity was observed, but the full report content was not inspected |
| `IH` | Inherited: available only through a prior conversation summary or handoff statement |
| `RC` | Reconstructed: appears in a derivative recreated from a summary, not in an original source |
| `NE` | Not established: available evidence does not support the proposition |

**Important:** `AV` verifies the surviving artifact's wording, not automatically the underlying historical/source-level proposition.

## 3. D-15AT / D-15AU source and reconstruction claims

| Claim ID | Atomic proposition | Evidence | Class | Current disposition |
|---|---|---|---|---|
| BB-01 | D-15AT original was reported as 24,321 bytes and 453 lines | D-15AV continuity record; prior handoff | IH, recorded in AV artifact | Historical metadata only; not independently checked against original bytes |
| BB-02 | D-15AT reported SHA-256 prefix `59990ECE` and suffix `BD2843` | D-15AV continuity record | IH, recorded in AV artifact | Incomplete digest fragment; cannot verify a candidate |
| BB-03 | D-15AU original was reported as an independent audit with verdict `PASS_WITH_RESTRICTIONS` | D-15AV continuity record and D-15AU reconstruction | IH / RC | Historical reported verdict only |
| BB-04 | D-15AU reconstruction explicitly identifies itself as reconstructed and not byte-for-byte recovered | D-15AU reconstructed record, § header and §6 | AV | Confirmed as a property of the reconstruction artifact |
| BB-05 | D-15AU reconstruction states that E4 was confirmed valid | D-15AU reconstructed record, F-AU-01 | RC | Preserved reported claim; source truth not independently verified |
| BB-06 | D-15AU reconstruction states that no-E4 leaves a fence opened at output line 222 unclosed and renders 11 state lines as code | D-15AU reconstructed record, F-AU-02 | RC | Preserved reported claim; source truth not independently verified |
| BB-07 | D-15AU reconstruction carries line accounting 223 + 11 = 234 | D-15AU reconstructed record, F-AU-04 | RC | Arithmetic independently checked; source line classification not established |
| BB-08 | D-15AU reconstruction carries 31 table lines, 20 titles and 172 body lines | D-15AU reconstructed record, F-AU-05 | RC | Counts are reported only; not reproduced from original table |
| BB-09 | D-15AU reconstruction carries DP-01 discrepancy between D-15AL line 129 and D-15AJ lines 283–284 | D-15AU reconstructed record, F-AU-06 | RC | Discrepancy reported in reconstruction; original comparison not performed |
| BB-10 | D-15AV found over-confirmatory language in the D-15AU reconstruction | D-15AV bounded audit, F-AV-02 | AV | Confirmed as a finding made by D-15AV about the reconstruction |
| BB-11 | D-15AU-R1 changes the provenance language to attribute findings to the supplied summary | D-15AU-R1, §§1–6 | AV | Confirmed as a property of D-15AU-R1 |
| BB-12 | D-15AU-R1 independently verifies the underlying D-15AT findings | D-15AU-R1, provenance notice and §9 | NE | Explicitly not claimed; source-level reproduction remains unavailable |

## 4. D-15AN inherited claims

| Claim ID | Atomic proposition | Evidence | Class | Current disposition |
|---|---|---|---|---|
| BB-13 | D-15AN was reported as 18,490 bytes | Prior conversation summary | IH | Metadata inherited; original artifact not fetched in this pass |
| BB-14 | D-15AN reported SHA-256 prefix `403DAC` and suffix `E1B0B` | Prior conversation summary | IH | Incomplete digest fragment; not an integrity check |
| BB-15 | D-15AN fixed findings F-AM-01, F-AM-02, F-AM-03 and F-AM-04 | Prior conversation summary | IH | Content and adequacy of fixes not independently inspected |
| BB-16 | D-15AN §4.2.4 describes D-15AL fence blocks as well-formed | D-15AO summary of its F-AO-01 | IH | Second-hand description; D-15AN and D-15AL source text unavailable |
| BB-17 | D-15AN's fence delimiters are actually malformed in the reported locations | D-15AO summary of F-AO-01 | IH | Not independently reproduced; requires D-15AN/D-15AL source bytes |

## 5. D-15AO inherited claims

| Claim ID | Atomic proposition | Evidence | Class | Current disposition |
|---|---|---|---|---|
| BB-18 | D-15AO was reported as 24,739 bytes and 328 lines | Prior conversation summary | IH | Metadata inherited; no original D-15AO fetch in this pass |
| BB-19 | D-15AO reported SHA-256 prefix `54C5A631` and suffix `DB9314` | Prior conversation summary | IH | Incomplete digest fragment; not an integrity check |
| BB-20 | D-15AO verdict was reported as `PASS_WITH_RESTRICTIONS` | Prior conversation summary | IH | Historical verdict only |
| BB-21 | F-AO-01 reports a D-15AN §4.2.4 misstatement about D-15AL fence blocks | Prior conversation summary | IH | Review target; no direct source reproduction |
| BB-22 | F-AO-02 reports quotation marks missing on lines 142–143 | Prior conversation summary | IH | Review target; exact file and lines not inspected |
| BB-23 | F-AO-03 reports backticks missing on lines 211 and 233 | Prior conversation summary | IH | Review target; exact file and lines not inspected |
| BB-24 | F-AO-04 reports a closing apostrophe on line 32 rather than line 31 | Prior conversation summary | IH | Review target; exact file and lines not inspected |
| BB-25 | D-15AO itself is a surviving remote artifact in the inspected branch | Branch inventory in D-15BA | IR | Not found among the eight mobile artifacts or 21 older audit directory entries; global absence not established |

## 6. Earlier v0.1 audit claims and temporal scope

| Claim ID | Atomic proposition | Evidence | Class | Current disposition |
|---|---|---|---|---|
| BB-26 | The older architecture report classifies HPSI v0.1 as a toolkit, not an inference runtime | Architecture conformance report, fetched from `feat/hpsi-core-container` | AV | Confirmed as the report's historical conclusion |
| BB-27 | The architecture report records missing decoders for ZSTD/codebook/low-rank/lookup/residual and future runtime work | Same report, §§1, 3, 6 | AV | Confirmed as the report's historical description of its audited HEAD |
| BB-28 | The architecture report states padding validation exists but is not invoked by `open`, `verify_all`, or CLI `hpsi verify` | Same report, §3.1 and notes | AV | Confirmed as a reported code-review finding; current code not re-executed here |
| BB-29 | The independent review maintains `ADERENTE COM PENDÊNCIAS` and records four precision issues | Independent review report, §§1–7 | AV | Confirmed as the historical review's conclusion |
| BB-30 | The final readiness report gives `APROVADO` for historical state `a7f6006` | Final readiness report, §14 | AV | Valid only for that specified historical state and scope |
| BB-31 | The final readiness report authorizes current production implementation | Final readiness report, §§12–14; later D-15 gate handoff | NE | Not supported; report approval was for historical v0.1 toolkit readiness, not current D-15 implementation |
| BB-32 | The Phase 4.7 archive's `user.tensor_roles` implementation is present in the code | Phase 4 archive reconciliation, §5 | NE | Explicitly rejected by that report; it records the archive claim as not homologated and implementation absent |
| BB-33 | The older November test counts prove tests pass on the current D-15 local HEAD | Historical reports plus later D-15 handoff | NE | Not established; test results are HEAD-specific and current D-15 gates are separately recorded |

## 7. Contradictions and evidence gaps

### 7.1 Historical approval versus current D-15 gates

The older `APROVADO` readiness result applies to the historical v0.1 toolkit state `a7f6006`. It cannot be promoted to current implementation authorization. The later D-15 gate state remains blocked/open as recorded in the project handoff.

### 7.2 Reported source confirmations versus actual available evidence

The reconstructed D-15AU initially used confirmatory wording for source-level findings. D-15AV correctly identified that as an evidence overstatement, and D-15AU-R1 corrected the attribution. The resulting corrected reconstruction is epistemically safer, but it does not upgrade the source claims to independently verified.

### 7.3 D-15AN / D-15AO remain uninspected

No full D-15AN or D-15AO byte sequence was fetched during this pass. Their sizes, digest fragments, verdicts, and findings remain inherited. The D-15AO fence/quotation/backtick/apostrophe observations must not be described as reproduced findings.

### 7.4 Historical archive report inconsistency

The Phase 4 archive reconciliation explicitly warns that the Phase 4.7 report described a `user.tensor_roles` implementation that was not present in the code/history examined there. The v0.1 architecture and readiness reports also describe that feature as not implemented. Treat any claim of implemented multi-role support as rejected unless new source code and tests are independently inspected.

## 8. AZ-2 disposition

**AZ-2 result:** `ATOMIC_CLAIMS_CLASSIFIED_WITH_SOURCE_GAPS_EXPLICIT`.

The matrix contains 33 atomic propositions. Of these:
- surviving report statements and artifact properties are directly verified where marked `AV`;
- GitHub directory identity is recorded where marked `IR`;
- D-15AN/D-15AO metadata and findings remain inherited where marked `IH`;
- source claims carried in reconstructions remain `RC`;
- claims unsupported by available evidence remain `NE`.

No inherited claim has been promoted to source-level verified.

## 9. Next step

Proceed to AZ-3 only against artifacts whose full contents are available. The next bounded review should target the six older reports already fetched and the eight mobile artifacts, while keeping D-15AN/D-15AO claims in the inherited/unverified register.

If D-15AN or D-15AO become available later, compare their exact bytes and contents before upgrading any related claim. If they do not, continue with the evidence actually available and preserve all unresolved findings.

## 10. Project gates and non-actions

The latest recorded D-15 gate state remains unchanged:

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

No tests were executed in this step. No fixture was downloaded. No code, format, dependency, policy, release, deployment, or production state was changed. No pull request or merge was created, and `main` was not modified.
