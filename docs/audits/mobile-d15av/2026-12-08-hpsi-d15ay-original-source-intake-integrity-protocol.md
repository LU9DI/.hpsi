# HPSI D-15AY — original source-artifact intake and integrity protocol

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Status:** `PROTOCOL_READY — SOURCE_BYTES_NOT_YET_RECEIVED`  
**Scope:** Documentary source recovery only

## 1. Purpose

This protocol defines how to receive, preserve, identify, and validate the original HPSI documentary artifacts required to replace summary-derived reconstructions with source-grounded review.

Priority targets:

- D-15AT: `2026-12-07-hpsi-d15at-d15ar-documentary-errata.md`
- D-15AU: `2026-12-07-hpsi-d15au-independent-d15at-audit.md`
- Related source material, if available: D-15AL and D-15AJ.

This protocol does not assert that any target file has been recovered. It does not treat a reconstructed document, copied summary, screenshot, or paraphrase as equivalent to original source bytes.

## 2. Intake principles

1. **Preserve first:** retain the received file unchanged before parsing, rendering, editing, or conversion.
2. **Separate originals from working copies:** originals are immutable evidence; any normalized or annotated version is a derivative.
3. **Hash the bytes:** calculate SHA-256 over the exact received byte sequence, not over copied text or a re-encoded representation.
4. **Record provenance:** identify the source device, folder, export method, acquisition date/time and person or process providing the file, to the extent known.
5. **Do not fill gaps:** missing sections, metadata, delimiters, quotations, and formatting must remain missing until supported by the source.
6. **Keep claims scoped:** successful intake establishes possession and integrity from the recorded acquisition point; it does not independently prove authorship, historical origin, or completeness of prior custody.
7. **No execution authority:** source intake does not authorize implementation, tests, fixture downloads, deployment, release, merge, or production use.

## 3. Minimum intake package

For each target, request:

- the original file in its native format (prefer the original `.md` file);
- any same-name backup or earlier/later copy, kept as a separate candidate;
- the original containing folder path, if available;
- file size and filesystem timestamps as reported by the source system;
- the source device or backup/export location;
- any existing SHA-256 value and the tool/method that produced it;
- a note identifying whether the file was edited, copied, synchronized, downloaded, or restored before delivery.

A ZIP archive is acceptable as a transport container. Preserve the ZIP itself and record its SHA-256 before extraction. Extract into a separate working directory; do not overwrite an existing candidate.

## 4. Chain-of-custody record

Create one record per received candidate using this schema:

| Field | Required value |
|---|---|
| Intake ID | Unique identifier, e.g. `INT-D15AT-001` |
| Target artifact | D-15AT, D-15AU, D-15AL, or D-15AJ |
| Received filename | Exact filename, including extension |
| Original source path | Exact path or `UNKNOWN` |
| Source medium | PC, backup, cloud export, external drive, other, or `UNKNOWN` |
| Acquisition timestamp | ISO 8601 with timezone, or `UNKNOWN` |
| Received timestamp | ISO 8601 with timezone |
| Byte size | Exact byte count |
| SHA-256 | 64-character lowercase hexadecimal digest |
| File format | Markdown, ZIP, DOCX, PDF, or other |
| Transformations before receipt | Explicit description or `UNKNOWN` |
| Custody notes | Factual observations only |

Do not infer unknown values. Preserve filesystem timestamps separately from the time the file was received.

## 5. Validation sequence

Perform the following steps in order:

### V1 — Preserve the received object

- Store the received object in a read-only originals area.
- Do not edit, rename, reformat, or normalize it.
- If received in an archive, preserve the archive and its digest independently of extracted files.

### V2 — Calculate integrity metadata

- Calculate SHA-256 from the received bytes.
- Record exact byte size.
- Record the hashing tool and environment.
- If a previously reported digest exists, compare it with the newly calculated digest and record the result without replacing either value.

### V3 — Identify candidate duplicates

- Compare exact SHA-256 values first.
- Equal hashes indicate byte-identical candidates.
- Different hashes indicate distinct byte sequences; they do not, by themselves, establish which candidate is authoritative.
- Never discard a different-hash candidate merely because its filename matches another file.

### V4 — Inspect structure without modifying the original

For Markdown candidates, record:

- line count under a stated counting method;
- newline convention (LF, CRLF, mixed, or undetermined);
- byte-order mark presence/absence;
- opening and closing fence counts and fence-language labels;
- trailing newline presence/absence;
- any decoding errors or replacement characters.

Any rendered or normalized inspection copy must be labeled as a derivative and must retain a link to the original intake ID and SHA-256.

### V5 — Establish source identity

Compare the received candidate against the reported metadata only when the comparison value is available.

For D-15AT, the previously reported metadata was **24,321 bytes** and a SHA-256 value with prefix `59990ECE` and suffix `BD2843`; the complete digest is unavailable in the current record. Treat this as an incomplete historical claim, not a verification target.

For D-15AU, a prior summary reported a completed independent audit and `PASS_WITH_RESTRICTIONS`, but no verified original byte size or complete SHA-256 is available in the current record. Treat the verdict as inherited summary information, not a source-verified finding.

Do not declare either candidate an exact historical match unless a complete expected digest or another independently verifiable identity basis is available.

## 6. Intake disposition states

Use only these states:

- `RECEIVED_UNVERIFIED` — bytes received; integrity and provenance checks incomplete.
- `INTEGRITY_VERIFIED` — size and SHA-256 calculated and recorded for the received bytes.
- `IDENTITY_CORROBORATED` — received candidate matches an independently available identity reference.
- `DUPLICATE_BYTE_IDENTICAL` — exact digest matches another candidate; retain both custody records.
- `DISTINCT_CANDIDATE_REQUIRES_REVIEW` — candidate differs from another copy and requires comparison.
- `REJECTED_INTAKE` — corrupt, unreadable, incomplete, or otherwise unsuitable, with reason recorded.
- `NOT_RECEIVED` — no source bytes were supplied.

`INTEGRITY_VERIFIED` must not be confused with `IDENTITY_CORROBORATED`.

## 7. Audit re-entry gate

A fresh source-level audit of D-15AT or D-15AU may begin only after all of the following are true:

1. the exact candidate bytes are preserved;
2. the candidate has an intake ID, byte size, and SHA-256;
3. provenance and pre-receipt transformations are recorded, including explicit unknowns;
4. the auditor can read the complete candidate without relying on a summary or reconstruction;
5. any comparison with predecessor metadata is stated with its actual evidentiary limits.

If only one target is received, audit only that target and identify the other as unavailable. Do not infer one document's content from the other.

The audit must cite the received candidate's intake ID and digest. Corrections should be issued as new derivative artifacts; never silently replace the preserved original.

## 8. Current recovery status

At protocol creation:

- D-15AT original: `NOT_RECEIVED`.
- D-15AU original: `NOT_RECEIVED`.
- D-15AL and D-15AJ originals: not established as received.
- D-15AU reconstruction and D-15AU-R1: summary-derived; not originals.
- D-15AX remote recovery: `REMOTE_RECOVERY_EXHAUSTED_WITHIN_INSPECTED_SCOPE`.

These statuses describe the evidence available to this workflow and do not prove global nonexistence of any source copy.

## 9. Explicit non-actions

This protocol performs no local PC or backup inspection. It does not modify prior audit artifacts, execute code or tests, download fixtures, alter project gates, create a pull request, merge branches, or modify `main`.

## 10. Next action

When a source becomes available, submit the original file or its containing ZIP. Apply Sections 3–7 to each candidate before making editorial or audit claims. If the source is on the Windows PC, the user must provide the file or archive; this workflow has no direct access to the local filesystem.

---

**Disposition:** `INTAKE_PROTOCOL_READY — WAITING_FOR_ORIGINAL_SOURCE_BYTES`
