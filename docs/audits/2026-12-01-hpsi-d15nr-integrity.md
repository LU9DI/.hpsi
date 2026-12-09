# D-15N-R - Integrity Verification and Closure Record

**Date:** 2026-12-01

**Audit root:** `C:\Users\lucas\HPSI`

**Baseline commit:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`

**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`

**Scope:** documentary integrity of the D-15N delivery, availability and hashes of the cited logs, and the separate R-2 manifest alias-versus-canonical risk. No implementation, test, workflow or contract change was made.

---

## 1. Gate and working-tree state

| Item | Pre-write observation |
|---|---|
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| Tracked modifications | 0 |
| Untracked paths (`git status --porcelain=v1`) | 72 |
| `.git/index.lock` | absent |
| D-15M report | present |
| D-15N report | **absent** (see Section 2) |

The 72 pre-write paths are the preserved 71-path D-15L baseline plus
`docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md`. No path was deleted,
moved, restored or hidden during this verification.

---

## 2. D-15N report integrity

### 2.1 Requested path

`docs/audits/2026-12-01-hpsi-d15n-audit.md`

| Check | Observation |
|---|---|
| Exists | **NO** |
| Size | not computable (no file) |
| Content | not available |
| SHA-256 of file bytes | **not computable** |
| Hash supplied in the D-15N delivery | `c7a9e2b0d8e5f4a3c9d6b2a1f8e7c9d0b1a2c3d4e5f6a7b8c9d0e1f2a3b4c5d6` |
| Match | **NO FILE TO MATCH** |

The hash above is recorded exactly as supplied in the D-15N delivery response. It is
not replaced by a presumed value. Because the file does not exist, no byte-level hash
can confirm or refute it.

### 2.2 Original D-15N path also checked

The original D-15N instruction also named:

`docs/audits/2026-12-01-hpsi-d15n-independent-closure-audit.md`

That path is also **absent**. `git ls-files -- 'docs/audits/*d15n*'` returns nothing,
`git log --all --oneline -- 'docs/audits/*d15n*'` returns nothing, and a recursive
search of `docs` for `D-15N` content returns no match.

Only `docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md` exists among the
2026-12-01 audit files. Its SHA-256 is
`CFCDCC59AE67ECCA28090D091895D9E96C70213BCB44088815C0C60F1F3B1D88`.

### 2.3 Effect on documentary verdict

The D-15N report cannot be confirmed as complete: its file, sections, evidence tables
and final report hash are absent. The stored delivery text is not a file and cannot be
substituted for the required artifact. This is a documentary divergence, not evidence
of a technical regression in D15J-01 through D15J-04.

---

## 3. Log availability and recomputed hashes

All logs below are temporary artifacts under
`C:\Users\lucas\AppData\Local\Temp\hpsi-d15n\`. They are available and were hashed
directly with SHA-256 (`Get-FileHash -Algorithm SHA256`).

| Log | Size (bytes) | Recalculated SHA-256 | D-15N delivery claim | Result |
|---|---:|---|---|---|
| `harness-run.log` | 5,602 | `AB8677453A11D3A4A9683709970F9F07D0B276E3F2298F2163CE6EDC83D23BB5` | same | **MATCH** |
| `full-test-rerun.log` | 106,432 | `7A099AEA3E27556F60EF288BA85F1CC33E390952E0F26871781295C6BA3FFD59` | same | **MATCH** |
| `doctest.log` | 3,044 | `F301CD03B079457BBA4883BB22AA2FE604E895F755F36C7D9D78F0A8E0305FF7` | same | **MATCH** |
| `full-test.log` (interrupted first run) | 65,586 | `A8BDBE5C3099FCD2703E57B2887D6388172982D568F91E1B4A9782460281F279` | preserved as incident, not a pass log | **AVAILABLE** |
| `clippy.log` | 864 | `FC99ECB0620832C76A8C726FE01F8948E8BEF68638E1B2CE52568C41E8D9B961` | same | **MATCH** |
| `unittest.log` | 1,156 | `40687CA380B109885471DA7A9513D22A1AFC09CC8C1AC9888141E7642F712353` | same | **MATCH** |
| `pytest-first.log` | 1,850 | `EA8E72207D1549BB991CF1010D64297F332349B435A308C42C7FBE31202491EB` | same | **MATCH** |

The log contents confirm the D-15N counts: 589 passed / 1 ignored / 40 suites
(exit 0); 9 doctests passed; clippy 0 warnings (exit 0); Python unittest 112 passed;
pytest 759 passed. The earlier 65,586-byte `full-test.log` is retained as an
interrupted harness run and is not used as proof of a completed suite.

---

## 4. R-2 - Manifest alias-versus-canonical collision

**Status:** open residual risk. **Not fixed in this report.**

### 4.1 Reproduction

The external audit harness was re-run without recompilation. Output log:
`C:\Users\lucas\AppData\Local\Temp\hpsi-d15n\d15nr-harness.log`,
size 3,518 bytes, SHA-256
`92E25EF8A8A8F39066CDC1C8D50F1A53303C97AC2CC3293DF5562FBF31EBA190`, exit 0.

Relevant output:

```text
ALIAS_CANONICAL=ACCEPTED
ALIAS_DUPLICATE=ERR b.weight: alias "shared" is declared twice, by "b.weight" and "a.weight"; one name belongs to one parameter
```

The accepted manifest has two entries: canonical `dense.weight`, and canonical
`other.weight` with `aliases: ["dense.weight"]`. `ArchitectureFacts::from_json`
accepts both. The rejected case has two entries whose aliases are both `shared`.

### 4.2 Scope of the ambiguity

`ArchitectureFacts::parse` rejects a duplicate canonical name at
`crates/hpsi-ops/src/orientation.rs:1169-1173`. It rejects an alias already claimed
as an alias by another entry at `orientation.rs:1177-1186`. It does **not** compare
an alias against another entry's canonical name, whether that canonical entry appears
earlier or later. The alias is also not used by the exact-name resolver:
`resolve_vq_pair` selects on `entry.get("name")` at `orientation.rs:2647-2649`.

The ambiguity therefore lives in the manifest/metadata plane, not in the
`user.source_tensors` duplicate rule that D15J-02 closed. It can nevertheless affect
consumers that interpret aliases, generated audit reports, and any future alias-aware
lookup. It does not by itself reopen D15J-02.

### 4.3 Difference from alias-alias duplication

Alias-alias duplication is rejected because the parser compares each new alias with
the aliases already recorded by previous entries. Canonical-alias collision is not
rejected because the parser never inserts canonical names into that alias set and
never checks whether an alias equals a previous or future canonical name. The two
inputs are therefore governed by different namespace rules.

### 4.4 Potential impact

- Two distinct parameter entries can claim one string, one as canonical and one as
  an alias, while the audit receives no invalid finding for that collision.
- A consumer that treats aliases as alternate names may resolve the string to the
  wrong parameter or to both, depending on its own precedence rule.
- The exact-name VQ resolver remains protected by the D15J-02 duplicate-provenance
  check and does not consult aliases, so this is not a silent VQ first-match path.

### 4.5 Contract needed before implementation

An explicit contract must decide whether canonical names and aliases share one
global namespace or whether aliases are advisory metadata. If they share a namespace,
the parser must reject an alias equal to any canonical name in either order. If
aliases are advisory, the contract must say that no resolver may use them and that
collisions are reported rather than silently accepted. The contract must also define
precedence and error wording.

### 4.6 Recommendation

Open an independent gate for R-2 before any implementation. Add tests for both
orders (alias-before-canonical and canonical-before-alias), preserve the existing
alias-alias rejection, and decide the namespace rule explicitly. Do not patch R-2 in
this D-15N-R step.

---

## 5. Technical result preservation

The technical results for D15J-01 through D15J-04 are not reopened by the missing
report. The available evidence remains consistent:

- D15J-01: reader-bound layout; clone accepted; reopened/re-sourced reader rejected
  before payload; payload counters zero.
- D15J-02: duplicate provenance rejected deterministically before payload;
  `audit_container` reports the same message.
- D15J-03: validated capability distinguished from public raw primitives; F-1d
  remains documented as a residual.
- D15J-04: the CI doctest step is present; 9 doctests pass. The literal
  `--no-fail-fast` flag is still absent from the CI invocation, as recorded in the
  D-15N delivery; no concrete D15J-04 failure reproduces.

No code, test, workflow or contract was changed to reach these observations.

---

## 6. Final Git state

| Item | Post-write observation |
|---|---|
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (unchanged) |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| Tracked modifications | 0 |
| Untracked paths | 73 = 72 pre-write + this complementary report |
| Existing untracked paths | preserved (no deletion/move/reorder) |
| `.git/index.lock` | absent |

The only repository file created in D-15N-R is this report.

---

## 7. Verdict

`D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`

Rationale: the technical D15J-01 through D15J-04 evidence is intact and no concrete
failure was reproduced, so the technical closure is preserved. The formal D-15N
artifact is absent and the delivered hash cannot be matched to any file, so the
documentary state cannot be certified as `D15J_CLOSED_DOCUMENTED`. The correction is
documentary: recover or reissue the D-15N report at its canonical path with a real
file SHA-256 and an integrity check. That requires separate authorization; it was not
performed here. R-2 remains a separate open risk for an independent gate.

---

## 8. Hash of this complementary report

The SHA-256 of this file is computed after the file is frozen and reported in the
delivery response. A file cannot contain its own final byte-level digest without
changing that digest.
