# HPSI D-15M - Baseline Reconciliation of D-15K and the D-15L Audit

**Date:** 2026-12-01 (America/Sao_Paulo)
**Repository:** `C:/Users/lucas/HPSI`
**Expected branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Expected HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
**Verdict:** `BLOCKED_EVIDENCE`

## 0. Executive determination

The repository is at the expected branch and HEAD, the four D-15K commits are present and
are ancestors of HEAD, the index is empty, no tracked file is modified, and all 71 untracked
paths from the D-15L baseline are preserved. The D-15K report exists and its SHA-256 is
`FAD482C435DEBBF7E2DAF6B5CBFB305455B61D29898DFC18E18F76D4C078CF37`.

**The required D-15L report does not exist.** The path
`docs/audits/2026-11-27-hpsi-d15l-independent-closure-audit.md` is absent from the working
tree, from the index and from all Git history reachable from HEAD. It therefore has no
content to reconcile and no SHA-256. No D-15L report records an initial HEAD, a final HEAD,
an audited SHA, a file inventory or a report hash.

The surviving D-15L command artifacts show that the D-15L test commands executed against
D-15K code: the full Rust log has 40 suites, 589 passed, 1 ignored, and the doctest log has
9 passed (1 `hpsi-format` + 8 `hpsi-ops`). Those are the D-15K counts, not the pre-D-15K
counts of 581 and 8. The D-15L external harness also observed the new reader-identity error
and the duplicate-provenance rejection. That is strong corroboration that D-15K code was
executed, but it is not a report and does not identify an exact audited commit.

Direct inspection of HEAD confirms that all four D-15K remediations are present in the source,
tests, active documentation and CI definition. The code-level remediation is therefore
visible, but the independent D-15L audit cannot be accepted as valid evidence because its
report and audited SHA are missing. This report does not substitute for that audit.

`BLOCKED_EVIDENCE` is required by the D-15M rule: if the HEAD audited by D-15L cannot be
identified, the audit is blocked. It is not `BASELINE_MISMATCH` because no surviving evidence
shows a pre-D-15K HEAD; the actual logs are 589/9. It is not `D15K_REMEDIATION_CONFIRMED`
because the condition 'subject to a valid independent audit' is not met. It is not
`CHANGES_REQUIRED` because no D15J-01 through D15J-04 failure was reproduced at HEAD.

B3.6 remains blocked. This reconciliation grants no PASS, performs no remediation and does
not authorize the next gate.

---

## 1. Baseline and working-tree state

All Git commands below ran in `C:/Users/lucas/HPSI`. The observations were taken before this
report was created.

| Check | Command | Observed | Result |
|---|---|---|---|
| Branch | `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` | PASS |
| HEAD | `git rev-parse HEAD` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | PASS |
| Index | `git diff --cached --name-status` | no output | PASS (empty) |
| Tracked modifications | `git status --porcelain=v1`, non-`??` lines | 0 | PASS (clean) |
| Untracked paths | `git status --porcelain=v1`, `??` lines | 71 | PASS (preserved) |
| Index lock | `Test-Path .git/index.lock` | absent | PASS |

The 71 untracked paths are the same set captured at the D-15L gate. The captured baseline
file is `C:/Users/lucas/AppData/Local/Temp/hpsi-d15l-initial-untracked.txt`, SHA-256
`962AFED18FA1F0A8FCDB924952B51413176912373779AE4C72A5961E17E6D43E`; it contains 71
`??` paths. A programmatic comparison against the current status returned:

```text
BASE_UNTRACKED=71
current=71
MISSING=0
ADDED=0
```

The paths include `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/`, the `.tmp-phase4/` evidence
tree, `fuzz/coverage/`, `prepare_gpt2_test.py`, and four `.bak` files. No untracked path was
moved, deleted, restored or staged in D-15M.

### 1.1 Audit-file inventory

| File | Exists | Size | Lines | SHA-256 |
|---|---:|---:|---:|---|
| `docs/audits/2026-11-26-hpsi-d15k-remediation.md` | yes | 18,722 | 268 | `FAD482C435DEBBF7E2DAF6B5CBFB305455B61D29898DFC18E18F76D4C078CF37` |
| `docs/audits/2026-11-26-hpsi-d15j-independent-capability-audit.md` | yes | 45,924 | 558 | `14980F88A60597C87FD895722CF85AE1B8D21F5B284F82D092A5997724ACDC77` |
| `docs/audits/2026-11-24-hpsi-d15i-owner-approval.md` | yes | 14,759 | 284 | `2A8C68B6668373E3B2278D5819D135140CFEB611AA0AD6DB2D53C36A899095DF` |
| `docs/audits/2026-11-27-hpsi-d15l-independent-closure-audit.md` | **NO** | - | - | **not computable** |

The D-15K report header records the starting commit `eba29c2fb11b8c012f30e7d6214c465b7f339533`
and the three implementation commits (lines 8-12); the report commit is `7fefc84` on top of
`b20f505`. Its validation table records 589 Rust tests and 9 doctests (lines 197-198). Its
closing statement records
`REMEDIATED_PENDING_INDEPENDENT_REVIEW` and says a new independent audit must verify
D15J-01 through D15J-04 (lines 251-266).

---

## 2. Verification of the four D-15K commits

Each commit was resolved with `git cat-file -t`, inspected with `git show -s`, and tested with
`git merge-base --is-ancestor <commit> HEAD`. Every ancestry command exited 0.

| Commit | Parent | Committed (ISO) | Subject | Ancestor of HEAD |
|---|---|---|---|---:|
| `714ce4d73fde266a6089a61f84b9f0f0b75b7ed3` | `eba29c2fb11b8c012f30e7d6214c465b7f339533` | 2026-11-27T16:16:49-03:00 | `fix(ops): bind projection layouts to reader identity` | yes |
| `33d3b55e1abc138a427dc6630ce44aa07d4195ba` | `714ce4d73fde266a6089a61f84b9f0f0b75b7ed3` | 2026-11-27T16:17:47-03:00 | `docs: document reader-bound projection capability and F-1d residual` | yes |
| `b20f505a0abcd5d9a51a9ba89a5d1924fffdeb8b` | `33d3b55e1abc138a427dc6630ce44aa07d4195ba` | 2026-11-27T16:18:00-03:00 | `ci: run workspace doctests` | yes |
| `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `b20f505a0abcd5d9a51a9ba89a5d1924fffdeb8b` | 2026-11-27T16:25:30-03:00 | `docs(d15k): record capability remediation and validation` | yes (HEAD) |

`git rev-parse HEAD^` returned `b20f505a0abcd5d9a51a9ba89a5d1924fffdeb8b`. The tree hash of
HEAD is `06223a5773039b927c2969a8ff0bc76abeb04ac5`; the tree hash of `b20f505` is
`0f301fe325ad4c139745a0385d8b6f1bb57f751a`. The difference is exactly one added file:

```text
docs/audits/2026-11-26-hpsi-d15k-remediation.md | 268 ++++++++++++++++++++++++
1 file changed, 268 insertions(+)
A docs/audits/2026-11-26-hpsi-d15k-remediation.md
```

Thus the implementation tree at `b20f505` and the report-bearing HEAD `7fefc84` have the same
code, tests, documentation and CI content. `7fefc84` adds only the D-15K report.

No commit adds the D-15L report. `git log --all --oneline --
'docs/audits/2026-11-27-hpsi-d15l-independent-closure-audit.md'` produced no output, and
`git ls-files --error-unmatch` returned 'pathspec ... did not match any file(s) known to git'.

---

## 3. Direct verification at HEAD

These checks inspect the expected HEAD `7fefc84`. The code and documentation at that commit
are the D-15K remediation; no pre-D-15K file was used as evidence.

| Finding | Direct evidence at HEAD | Result |
|---|---|---|
| D15J-01 | private reader identity on `ProjectionLayout`; identity check before `PreparedVq::new`; A/A, clone, reopened, same-source and table tests | **present / code-level PASS** |
| D15J-02 | duplicate provenance rejected before first-match `find`; order-independent error; regression tests | **present / code-level PASS** |
| D15J-03 | live policy scopes the claim to the validated path and records F-1d; README and type docs agree | **present / documentation-level PASS** |
| D15J-04 | Rust matrix job runs `cargo test --workspace --doc` after the all-targets test | **present / CI-definition-level PASS** |

### 3.1 D15J-01 - reader-bound projection capability

`crates/hpsi-format/src/reader.rs:49-71` defines `ReaderIdentity(u64)` with a private tuple
field and no public constructor. The compile-fail doctest at lines 58-62 attempts
`ReaderIdentity(1)` and must fail. `ModelReader` stores the private field `identity` at
lines 73-84; `ModelReader::open` mints it, and `ModelReader::identity()` at line 322 returns
the opaque token.

`crates/hpsi-ops/src/vq.rs:1404-1412` defines `ProjectionLayout` with a private
`reader_identity` field among six private fields. `ProjectionLayout::new` is `pub(crate)`
(lines 1421-1437) and captures the identity; the accessor `reader_identity()` is private
(lines 1439-1441). The only production minting site is `resolve_vq_layout` after
`resolve_vq_pair` validation (`crates/hpsi-ops/src/orientation.rs:2582`).

`ProjectionExecutor::new` at `crates/hpsi-ops/src/vq.rs:1970-1979` first compares
`layout.reader_identity()` with `reader.identity()` and returns
`projection layout was minted from a different reader instance; resolve it again against this reader`
before calling `PreparedVq::new` at line 1977. The check therefore precedes codebook or
selector payload reads. `matvec_hpsi_rows` delegates to the same constructor at lines
2024-2031 and has no second path.

The D-15K regression tests at `crates/hpsi-ops/tests/orientation_contract.rs:1832-1932`
cover: A/A acceptance, clone acceptance, rejection by a reopened reader over the same bytes,
rejection by a second open over the same `Arc<MemorySource>`, and rejection of a table-role
reader. The rejection tests assert `payload_bytes_read == 0` (for example lines 1873-1877,
1898 and 1927-1931). The D-15L harness independently printed:

```text
A_A=OK payload_read=544
CLONE_IDENTITY_EQUAL=true
REOPEN=ERR projection layout was minted from a different reader instance; resolve it again against this reader
REOPEN_PAYLOAD=0
SAME_SOURCE=ERR projection layout was minted from a different reader instance; resolve it again against this reader
SAME_SOURCE_PAYLOAD=0
TABLE_EXECUTOR=ERR projection layout was minted from a different reader instance; resolve it again against this reader
TABLE_PAYLOAD=0
```

Those harness lines are in
`C:/Users/lucas/AppData/Local/Temp/hpsi-d15l-harness.log` (2,962 bytes, SHA-256
`E4C6EBD839E219625E4A75FB45EBA7D11DFC5CD993F6112DCD40283FC165FFDB`), timestamped
2026-12-01T10:18:00-03:00. They corroborate the HEAD code but are not a D-15L report.

### 3.2 D15J-02 - duplicate provenance

`crates/hpsi-ops/src/orientation.rs:2613-2632` defines `ensure_unique_provenance`, which
scans every non-empty string `name`, records repeats in a `HashSet` and a sorted `BTreeSet`,
and returns the lexicographically first duplicate with:

```text
{name}: user.source_tensors declares the same tensor more than once
```

`resolve_vq_pair` calls it at line 2646, before the `entries.iter().find(...)` selection at
lines 2647-2654. A duplicate therefore cannot silently win by being first. Empty and
non-string names are skipped by this helper, but `audit_entry` still rejects them; the D-15L
harness observed `WHITESPACE_DUPLICATE=ERR provenance entry lacks a string name` and
`WHITESPACE_PAYLOAD=0`, so the whitespace case does not become a first-wins path.

`git diff eba29c2..714ce4d` adds exactly eight `#[test]` functions to
`crates/hpsi-ops/tests/orientation_contract.rs`; the file had 52 test attributes before the
commit and 60 after it. The current 60 tests include:

- `projection_layout_is_accepted_by_the_reader_that_minted_it`
- `projection_layout_is_accepted_by_a_clone_of_its_reader`
- `projection_layout_is_rejected_by_a_reopened_reader_with_the_same_bytes`
- `projection_layout_is_rejected_by_a_second_reader_over_the_same_source_object`
- `projection_layout_cannot_be_transplanted_onto_an_embedding_table_reader`
- `duplicate_provenance_is_rejected_for_the_requested_name`
- `duplicate_provenance_is_rejected_regardless_of_entry_order`
- `a_unique_provenance_entry_still_resolves`

The two duplicate tests are at `crates/hpsi-ops/tests/orientation_contract.rs:1934-1976`;
the unique-entry control is at lines 1978-1983. The D-15L harness independently rejected
identical duplicates and conflicting duplicates in both orders, each with
`payload_read=0` (log lines `DUPLICATE_IDENTICAL`, `DUPLICATE_PROJECTION_FIRST`,
`DUPLICATE_TABLE_FIRST`).

One out-of-scope observation is recorded for completeness: an architecture manifest that
declares a canonical name also used as another entry's alias is still accepted by
`ArchitectureFacts::from_json` (`ALIAS_CANONICAL=ACCEPTED expectations=2` in the harness).
This is a manifest metadata ambiguity, not a `user.source_tensors` duplicate and not a
capability path: aliases are not used by the exact-name resolver, so it does not mint a
`ProjectionLayout` or select a role. It remains a separate review item, not a D15J-02
recurrence.

### 3.3 D15J-03 - live documentation and F-1d

`docs/orientation-policy.md:68-75` now says that an indexed table cannot obtain the
projection capability, that `LookupLayout` is not a projection capability, and that this is
a statement about the validated capability, not every arithmetic primitive. It explicitly
points to section 3.1.

`docs/orientation-policy.md:77-109` is section 3.1. It records the reader-bound layout,
clone semantics, reopened-reader rejection, the distinction from D-15f content binding, and
the F-1d residual: `VqMatrixView::new`/`matvec` and `ModelReader::read_block` remain public
raw primitives that can be used without a `ProjectionLayout`. Lines 218-224 repeat the
reader-instance and F-1d limits. `README.md:622-623` records the same distinction, and
`crates/hpsi-ops/src/vq.rs:1115-1125` documents `VqMatrixView` as a low-level primitive
rather than a capability.

`F-1d` is therefore present in active documentation, not only in historical D-15/D-15G/D-15I
audit records. The absolute isolation claim that D-15J-03 identified at the old lines 68-73
is no longer present.

### 3.4 D15J-04 - doctests in CI

`.github/workflows/ci.yml:58-68` shows the Rust matrix job running formatting, Clippy,
`cargo test --workspace --all-targets`, and then:

```yaml
- name: Run doctests
  run: cargo test --workspace --doc
```

The doctest step is inside the same `rust` job, after the all-targets test, on the full
`ubuntu-latest`, `windows-latest`, `macos-latest` matrix. The D-15K report records the same
change at lines 131-138. The local D-15L doctest log has 1 `hpsi-format` and 8 `hpsi-ops`
compile-fail/doctest results, for 9 passed, including the new `ReaderIdentity` probe.

---

## 4. Test-count reconciliation

### 4.1 The two count sets

| Baseline | Rust all-targets | Ignored | Doctests | Evidence |
|---|---:|---:|---:|---|
| `eba29c2` (pre-D-15K, D-15J) | 581 passed | 1 | 8 | D-15J report validation table, lines 513-514 |
| `7fefc84` / `b20f505` (D-15K) | 589 passed | 1 | 9 | D-15K report lines 197-198; current D-15L logs |
| Delta | +8 | 0 | +1 | eight new `orientation_contract` tests; new `ReaderIdentity` compile-fail doctest |

`581 + 8 = 589`. The eight additions are the eight test functions listed in section 3.2;
`52 + 8 = 60` for `orientation_contract`. The one doctest addition is
`ReaderIdentity(1)` at `crates/hpsi-format/src/reader.rs:58-62`; the eight pre-existing
`hpsi-ops` compile-fail probes are unchanged (8 + 1 = 9).

This is not a 589-versus-581 regression. It is the difference between the pre-D-15K baseline
and the D-15K tree. A count of 581/8 paired with a claim of auditing D-15K would be
internally inconsistent with HEAD's source and test inventory; it is the pre-D-15K set.

### 4.2 D-15L execution evidence

The remaining D-15L artifacts are outside the repository under
`C:/Users/lucas/AppData/Local/Temp/`:

| Artifact | Size | SHA-256 | Last write | Observed |
|---|---:|---|---|---|
| `hpsi-d15l-full-test.log` | 106,434 | `7B87858C98397B00384775D18D16A60C8345B2894B9BD49902F7A7C0A6241217` | 2026-12-01T10:27:44-03:00 | 40 suites, 589 passed, 0 failed, 1 ignored |
| `hpsi-d15l-doctest.log` | 3,268 | `D71B42A4121FD2AC8F8844B3B0B8A79336AEE3ADD6B013C03269C6516BAC40BE` | 2026-12-01T10:32:02-03:00 | 1 + 8 doctests passed |
| `hpsi-d15l-harness.log` | 2,962 | `E4C6EBD839E219625E4A75FB45EBA7D11DFC5CD993F6112DCD40283FC165FFDB` | 2026-12-01T10:18:00-03:00 | A/A, clone, reader rejection, duplicate rejection, whitespace rejection, alias observation |

These timestamps are after the D-15K commits (2026-11-27T16:16-16:25-03:00) and before this
reconciliation. The logs show 589 and 9, and the harness shows the exact new error string and
new duplicate error. That is evidence that the commands ran against D-15K code. It is not
evidence of an exact HEAD: the logs contain no `git rev-parse`, branch, tree hash or report
hash. `b20f505` and `7fefc84` have the same code tree, so even a code-level match cannot
distinguish them.

The D-15L report is absent, so there is no authoritative D-15L statement of counts, toolchain,
commands, A/A results or verdict. A conversational summary is not a durable audit artifact,
has no SHA-256, and cannot be tied to a commit. The 581/8 figure in the later narrative
matches the pre-D-15K set; the executable log does not. The contradiction is itself a reason
the evidence is blocked, not a reason to choose the earlier baseline.

### 4.3 Toolchain and suites

The D-15K report records `RUSTUP_TOOLCHAIN=1.85.0-x86_64-pc-windows-msvc` and
`C:/Users/lucas/.cargo/bin/cargo.exe` (line 193). The D-15L commands in this session used the
same pinned toolchain and cargo path. D-15K records Python 3.14.6, pytest 8.4.2 and NumPy
2.5.1 locally (line 220). CI remains on Python 3.12. The Rust full run covers 40 suites; the
single ignored test is the on-demand `container_mutation_fuzz_campaign`.

The required validation outcomes recorded by D-15L are:

| Command | Observed |
|---|---|
| `cargo test --workspace --all-targets --no-fail-fast` | exit 0; 589 passed, 0 failed, 1 ignored; 40 suites |
| `cargo test --workspace --doc` | exit 0; 9 passed (1 + 8) |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0; no warnings |
| `cargo fmt --all -- --check` | exit 0 |
| `python -m unittest discover -s tests -p "test_*.py"` | 112 tests, OK |
| `python -m pytest tests -q` | first run aborted with exit -1 and no traceback; isolated `P2-noconfig` passed; full rerun 759 passed in 345.95 s |

The first pytest interruption is recorded as an intermittent event of undetermined cause,
not as a reproducible functional failure and not as something to discard. The isolated case
and the full rerun both passed. No repository file changed between those pytest attempts.

The D-15K targeted binaries (132 tests: 60 + 11 + 16 + 24 + 21) were run by D-15K and are
recorded in its report at line 203. D-15M did not re-run them; they are not substituted for
the missing D-15L report.

---

## 5. D-15L evidence reconciliation

| Required D-15L element | Finding |
|---|---|
| Report file at the required path | **absent** |
| Report SHA-256 | **not computable** |
| Initial branch/HEAD in a D-15L report | **not recorded** |
| Final branch/HEAD in a D-15L report | **not recorded** |
| Audited SHA | **not recorded** |
| File/line evidence and verdict | **not recorded in a durable report** |
| Surviving command logs | present outside the repository; 589/9 and new-code behavior |

The absence is not a Git artifact: `git log --all` has no entry for the path and `git ls-files`
rejects it as unknown. The file was not created and then deleted in a committed tree; it was
never tracked.

### 5.1 What can and cannot be concluded

Can be concluded:

- HEAD is exactly the expected D-15K report commit.
- The four commits exist and are ancestors of HEAD.
- The working tree has no tracked changes and preserves the 71-path untracked baseline.
- The four remediations are present in HEAD's source, tests, documentation and CI definition.
- The surviving D-15L logs ran against D-15K code (589/9, new error, duplicate rejection).

Cannot be concluded:

- That D-15L was executed at `7fefc84` rather than at `b20f505` or a working tree with the same
  code.
- That the D-15L report's counts, file references, initial/final state or verdict existed.
- That D-15L is a valid independent closure audit for D15J-01 through D15J-04.
- That the D-15J verdict may change on D-15L evidence.

### 5.2 Baseline-mismatch hypothesis

`BASELINE_MISMATCH` would require evidence that D-15L examined another HEAD. The only
executable D-15L artifact says 589 tests and 9 doctests and exercises the new identity code,
so it is not a pre-D-15K run. The 581/8 figures are exactly the pre-D-15K set and are
consistent with a stale summary, not with the log. With no D-15L report, the exact HEAD
cannot be selected; a mismatch cannot be proven and a match cannot be certified.

### 5.3 Verdict rationale

`BLOCKED_EVIDENCE` is the only verdict that respects both observations: the code-level
remediation is present, but the independent audit artifact required to validate it is
missing. `D15K_REMEDIATION_CONFIRMED` would require a valid independent audit; that
condition is exactly what is absent. `CHANGES_REQUIRED` would require an in-scope failure at
HEAD; none was reproduced. `BASELINE_MISMATCH` would require an identified older HEAD; the
surviving execution is D-15K code, not older code.

To unblock, the independent reviewer must produce a durable report at the required path
containing the initial and final branch/HEAD, commit ancestry, commands, counts, A/A and
adversarial results, file/line references, a verdict and the report SHA-256; alternatively,
a new independent closure audit must be run at `7fefc84`. Until then the D-15K remediation
is `REMEDIATED_PENDING_INDEPENDENT_REVIEW`, not PASS.

---

## 6. Residuals and boundaries

- **D15J-05:** `EmbeddingBinding` remains a public-field report DTO, not an encapsulated
  proof. D-15M did not change it.
- **D15J-06:** workspace `unsafe_code = "forbid"` is still not inherited by crate manifests.
  No current unsafe path was exercised.
- **F-1d / D-18:** `VqMatrixView::new` + `matvec` and `ModelReader::read_block` remain public
  low-level primitives. The live docs now register this; it is not a D15J-01 recurrence.
- **D-15f:** reader identity is instance binding, not content binding. Reopening the same
  bytes deliberately gets a new identity.
- **Manifest aliases:** the observed canonical/alias collision is a separate metadata
  ambiguity; it does not select a source tensor or mint a projection capability. It is not
  counted as a D15J-02 failure.
- **B3.6:** remains blocked. This report does not grant PASS, does not close D-15J and does
  not authorize the next gate.

---

## 7. Final Git state

The only repository write in D-15M is this report. After writing it, the expected state is:

| Check | Expected after report |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Index | empty |
| Tracked modifications | 0 |
| Untracked paths | 72 = the 71-path D-15L baseline + this report |
| New tracked/untracked code or test files | 0 |

The report SHA-256 is reported in the delivery response after the file is frozen; a file
cannot contain a stable hash of itself. No commit, push, merge, rebase, tag, release or
deploy was performed. No code, test, workflow, contract or historical audit was modified.

---

## 8. Method and commands

- `git rev-parse --abbrev-ref HEAD`; `git rev-parse HEAD`; `git status --porcelain=v1`;
  `git diff --cached --name-status`.
- `git cat-file -t`; `git show -s --format='%H%n%P%n%an%n%ad%n%s'`;
  `git merge-base --is-ancestor <commit> HEAD` for each of the four commits.
- `git diff --stat b20f505..HEAD`; `git diff --name-status b20f505..HEAD`;
  `git rev-parse HEAD^{tree}` and `b20f505^{tree}`.
- `git log --all --oneline -- <D-15L path>`; `git ls-files --error-unmatch <D-15L path>`.
- `Get-FileHash -Algorithm SHA256`, `Get-Item`, and line counts for the audit files and
  surviving D-15L artifacts.
- Direct `read`/`grep` inspection of `reader.rs`, `vq.rs`, `orientation.rs`,
  `orientation_contract.rs`, `docs/orientation-policy.md`, `README.md` and `.github/workflows/ci.yml`.
- No validation suite was re-executed for D-15M; the counts are reconciled from the D-15K
  report, direct HEAD inventory, and the surviving D-15L command logs listed in section 4.2.
