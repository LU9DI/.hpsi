# HPSI D-15AX — expanded remote source-artifact recovery

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile`  
**Status:** `EXPANDED_REMOTE_SEARCH_COMPLETE — ORIGINAL_D15AT_D15AU_NOT_FOUND_IN_INSPECTED_REMOTE_SOURCES`

## 1. Purpose and boundary

This report records an expanded remote recovery attempt for the original HPSI documentary artifacts D-15AT and D-15AU, including D-15AL and D-15AJ as related source material. It does not claim access to the user's Windows PC, local filesystem, private backups, or uninspected external accounts.

## 2. GitHub branch inventory

The repository branch search returned three branches across its paginated results:

- `audit/d15av-mobile`
- `feat/hpsi-core-container`
- `main`

No additional branch was returned by the completed branch-search pages.

## 3. Remote branch and history inspection

### 3.1 `feat/hpsi-core-container`

- Inspected the `docs/audits` directory: 21 entries.
- No filename matching D-15AT, D-15AU, D-15AL, D-15AJ, or the reported 2026-12-07 source filenames was present.
- Inspected the branch's recursive Git tree: 152 entries, `truncated=false`.
- No path matching D-15AT, D-15AU, D-15AL, D-15AJ, or the 2026-12-07 source filenames was present.
- Inspected the branch's visible commit page (30 commits returned). The returned commit messages contained no D-15AT/D-15AU identifier.

### 3.2 `main`

- Inspected the visible commit history: 2 commits, dated 2026-11-02.
- Neither returned commit message references D-15AT or D-15AU.
- Earlier repository code searches against the default branch for the exact reported D-15AT and D-15AU filenames returned no results.

### 3.3 `audit/d15av-mobile`

This is the already established mobile recovery branch containing the D-15AV continuity and reconstruction records, D-15AU-R1, and D-15AW. Those records are reconstructions/recovery documentation, not the original D-15AT or D-15AU byte sequences.

### 3.4 Commit search

GitHub commit searches scoped to `LU9DI/.hpsi` for `D-15AT` and `D-15AU` returned zero matching commits.

## 4. ChatGPT Library search

A new Library-scoped search was performed using the exact reported D-15AT and D-15AU filenames and a combined HPSI/D-15AT/D-15AU/D-15AL/D-15AJ query. Title-focused searches were also performed.

No matching original D-15AT or D-15AU file was returned. The semantic search returned unrelated artifacts and does not establish that no copy exists anywhere in the Library or in any inaccessible source.

## 5. Findings

| ID | Finding | Status |
|---|---|---|
| AX-01 | All three branches returned by repository branch search were accounted for | Confirmed within returned branch-search pages |
| AX-02 | `feat/hpsi-core-container` recursive tree contains no D-15* source artifact paths | Confirmed; 152 entries, not truncated |
| AX-03 | Visible `main` history contains no D-15AT/D-15AU commit message | Confirmed for 2 returned commits |
| AX-04 | Scoped commit searches for D-15AT and D-15AU returned zero matches | Confirmed search result |
| AX-05 | Library title/semantic searches did not locate the named originals | Not located in inspected results |
| AX-06 | Local Windows filesystem and backups were inspected | **Not performed; no PC access** |

## 6. Provenance and limits

The search does not prove global nonexistence. It covers the repository branches and GitHub history exposed by the connected GitHub operations, the inspected recursive tree and directory, and the returned Library search results. It does not inspect local `C:\Users\lucas\HPSI`, other devices, external drives, cloud backups, unreturned Library items, deleted Git objects, or inaccessible repositories.

The D-15AU reconstruction and D-15AU-R1 remain explicitly summary-derived. They must not be relabeled as original recovered files, and their inferred content must not be used as source-level evidence for a fresh audit of D-15AT or D-15AU.

## 7. Decision and next gate

**Decision:** `REMOTE_RECOVERY_EXHAUSTED_WITHIN_INSPECTED_SCOPE`.

The next technically valid step is to inspect a local or backup source when it becomes accessible, or to obtain an exact original file from another retained copy. If no original bytes become available, continue only with bounded documentary work and clearly attributed inherited findings.

No implementation, test execution, fixture download, release, deployment, merge, or production authorization was performed. The `main` branch was not modified.
