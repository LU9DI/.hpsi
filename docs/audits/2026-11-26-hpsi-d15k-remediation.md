# D-15K - Capability remediation for D-15J-01 through D-15J-04

**Status:** `REMEDIATED_PENDING_INDEPENDENT_REVIEW`

**Remediation date:** 2026-11-26
**Repository:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Initial HEAD:** `eba29c2fb11b8c012f30e7d6214c465b7f339533`
**Reader-binding / provenance commit:** `714ce4d73fde266a6089a61f84b9f0f0b75b7ed3`
**Documentation commit:** `33d3b55e1abc138a427dc6630ce44aa07d4195ba`
**CI commit:** `b20f505a0abcd5d9a51a9ba89a5d1924fffdeb8b`
**Final implementation HEAD:** `b20f505a0abcd5d9a51a9ba89a5d1924fffdeb8b`

> This report records remediation evidence. It is not an independent re-audit, it does not change the D-15J verdict, and it does not authorize B3.6. The D-15K report commit is made on top of the three implementation commits above; a commit cannot contain its own hash.
>
> No historical D-15, D-15G, D-15I or D-15J document was edited. D15J-05, D15J-06, F-1d and D-18 were not implemented.

---

## 1. Verdict

`REMEDIATED_PENDING_INDEPENDENT_REVIEW`.

The four in-scope findings are addressed at the code, documentation and CI layers:

| Finding | D-15J severity | D-15K disposition |
|---|---|---|
| D15J-01 - projection capability transferable across readers | P1, FAIL | Code fixed; regression tests pass; before/after harness reproduces the rejection. |
| D15J-02 - duplicate provenance is first-wins in the resolver | P2, FAIL | Code fixed before first-match selection; duplicate and order-independent tests pass. |
| D15J-03 - live documentation overclaims isolation and omits F-1d | P2, FAIL | Live policy, README and `vq.rs` docs now state the reader binding, the reopen limitation and the F-1d residual. |
| D15J-04 - CI does not run compile-fail doctests | P2, PARTIAL | `cargo test --workspace --doc` added to the existing Rust CI job. |

This is not a claim that D-15J is closed. The D-15J verdict remains `CHANGES_REQUIRED`; an independent reviewer must attack the new binding and the duplicate rule, and B3.6 remains blocked until a new independent audit passes.

---

## 2. Authorization and scope

Implemented only D15J-01, D15J-02, D15J-03 and D15J-04.

Explicitly not implemented:

- D15J-05 (`EmbeddingBinding` public fields and report-vs-proof naming).
- D15J-06 (workspace `unsafe_code = "forbid"` not inherited by crates).
- F-1d (public raw VQ view / raw block reads remain unchecked).
- D-18 hardening, D-15f content binding, a new matvec/runtime path, bridge `ArchitectureFacts`, Manifest v3 or physical-v0.1 changes.

The remediation does not use `unsafe`, a public capability constructor, a conversion trait, a forged struct literal or a private-field bypass. All new checks and tests use the safe public API or crate-private resolver code.

---

## 3. Gate and working-tree discipline

| Check | Observed | Result |
|---|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | PASS |
| Initial HEAD | `eba29c2fb11b8c012f30e7d6214c465b7f339533` | PASS |
| Parent of initial HEAD | `adeec153a62a368ad8430faa8381dbf20a8748f1` | PASS |
| Index before changes | empty; no staged paths | PASS |
| Tracked tree before changes | clean | PASS |
| D-15I approval integrity | SHA-256 `2A8C68B6668373E3B2278D5819D135140CFEB611AA0AD6DB2D53C36A899095DF` (14,759 bytes) | unchanged |
| D-15J audit integrity | SHA-256 `14980F88A60597C87FD895722CF85AE1B8D21F5B284F82D092A5997724ACDC77` (558 lines) | unchanged |
| Untracked inventory at gate | 71 paths | preserved |
| Untracked inventory at close | 71 paths after the report commit | preserved |

Every untracked working path was preserved. No `git add -A`, `git reset --hard`, `git clean`, `git restore` of working files, repository-file deletion, move, `git checkout`, `git stash`, push, merge, rebase, tag or release was used. Index operations were explicit path staging for the four intended commits plus one `git restore --staged` to split documentation and CI from the code commit. A zero-byte stale `.git/index.lock` left by a failed composite command was removed after confirming that no `git` process was running; it was not repository content.

### 3.1 Correction to the D-15J "73" inventory figure

D-15J section 2.1 reports 73 untracked "status entries" at its gate. That figure was a counting artifact, not 73 filesystem paths.

The captured gate output contained exactly 71 path lines beginning with `??`, plus two diagnostic header lines (`porcelain=` and `others=`), for 73 text lines total. A programmatic comparison of the captured initial path set with the current `git status --porcelain=v1` path set produced:

```text
initialCount=71
currentCount=71
missing=[]
added=[]
equal=true
```

Therefore this report records **71**, not 73. No file was deleted, moved, restored or hidden, and no ignored/real delta explains the two non-path lines. The D-15J narrative is corrected here explicitly rather than silently repeated.

---

## 4. Remediation

### 4.1 D15J-01 - bind the projection layout to the reader that minted it

**Design.**

- `hpsi-format` now has an opaque, process-local `ReaderIdentity(u64)` with a private tuple field and no public constructor (`crates/hpsi-format/src/reader.rs:49-79`).
- `ModelReader::open` mints the identity; `ModelReader::clone` preserves it because the clone shares the same opened source instance and the same identity (`reader.rs:322-330`).
- Stats moved to `Arc<AtomicStats>` so the clone shares the counters rather than creating a second view of the same reader. This is deliberate and documented in the type.
- `ProjectionLayout` carries a private `reader_identity` field. `ProjectionLayout::new` remains `pub(crate)`; production code calls it only from the audited resolver after provenance, role, orientation and selector-stream validation (`crates/hpsi-ops/src/orientation.rs:2582`; `crates/hpsi-ops/src/vq.rs:1405`). One crate-internal unit test also calls it with a test reader.
- `ProjectionExecutor::new(reader, layout)` compares `layout.reader_identity()` with `reader.identity()` **before** `PreparedVq::new`, so no codebook or selector payload is read for a foreign reader (`vq.rs:1970-1975`).
- The error is: `projection layout was minted from a different reader instance; resolve it again against this reader`.
- `matvec_hpsi_rows` continues to delegate to `ProjectionExecutor::new` (`vq.rs:2024-2031`), so it inherits the same check rather than opening a second path.

**Security property.**

Safe code can copy, compare or hash a `ReaderIdentity`, but cannot construct one for another reader. The compile-fail doctest `ReaderIdentity(1)` fails on the private field. A layout from reader A is therefore usable only with A or a clone of A; B, an independently opened reader over the same bytes or the same `Arc<MemorySource>`, is rejected.

This is instance binding, not D-15f content binding. Reopening the same bytes deliberately creates a new instance and requires resolving again. The identity is not a path, a content digest, a size or a memory address.

### 4.2 D15J-02 - reject duplicate provenance before selection

`resolve_vq_pair` now calls `ensure_unique_provenance(entries)` before the first-match `find` (`orientation.rs:2613-2649`). The helper:

- scans every non-empty `name` in `user.source_tensors`;
- records repeated names in a `HashSet` and a sorted `BTreeSet`;
- reports the lexicographically first duplicate so the error does not depend on entry order;
- uses the same wording as `audit_container`: `{name}: user.source_tensors declares the same tensor more than once`.

This applies to both projection and lookup resolution because both go through `resolve_vq_pair`. Empty or non-string names are left to the existing audit/validation rules rather than being reclassified by this helper.

### 4.3 D15J-03 - correct the live documentation

`docs/orientation-policy.md` now:

- replaces the absolute "never" claim with a statement scoped to the layout-mediated path;
- adds section 3.1, which states that the projection capability is bound to the opened reader, that a clone preserves identity, and that a reopened same-bytes reader gets a new identity and must re-resolve;
- distinguishes the reader binding from D-15f content binding;
- records F-1d as an accepted D-18 residual: public `VqMatrixView` and `ModelReader::read_block` still expose raw payload arithmetic without the layout checks;
- states that the validated path is not a sandbox around every public low-level primitive.

`README.md` and the `vq.rs` type docs were updated with the same distinction: `ProjectionLayout` is the capability; `VqMatrixView` is a low-level arithmetic primitive, not a provenance-checked capability; `ProjectionExecutor` accepts a clone but not a reopened reader.

### 4.4 D15J-04 - run compile-fail doctests in CI

`.github/workflows/ci.yml` now has a `Run doctests` step in the existing Rust matrix job:

```yaml
- name: Run doctests
  run: cargo test --workspace --doc
```

The step runs after `cargo test --workspace --all-targets`, so the compile-fail evidence is no longer omitted from the matrix. The local doctest run is 9 passed (1 `hpsi-format` + 8 `hpsi-ops`); the eight pre-existing `hpsi-ops` probes are unchanged, and the new `ReaderIdentity` compile-fail probe accounts for the ninth.

---

## 5. Adversarial coverage

All tests below are committed in `crates/hpsi-ops/tests/orientation_contract.rs` unless noted. `orientation_contract` runs 60 tests in total; the eight new cases are:

| Required case | Test | Result |
|---|---|---|
| A/A succeeds | `projection_layout_is_accepted_by_the_reader_that_minted_it` | PASS |
| Clone succeeds | `projection_layout_is_accepted_by_a_clone_of_its_reader` | PASS |
| A/B with the same metadata rejected | `projection_layout_is_rejected_by_a_reopened_reader_with_the_same_bytes` and `..._by_a_second_reader_over_the_same_source_object` | PASS; both assert `payload_bytes_read == 0` |
| A/B `embedding_table` rejected | `projection_layout_cannot_be_transplanted_onto_an_embedding_table_reader` | PASS; resolver also rejects the table role, and the executor rejects the foreign layout before payload |
| Contradictory metadata rejected | `duplicate_provenance_is_rejected_regardless_of_entry_order` (projection then table, and table then projection) | PASS |
| Duplicate provenance rejected | `duplicate_provenance_is_rejected_for_the_requested_name` | PASS; exact audit wording |
| Unique provenance preserved | `a_unique_provenance_entry_still_resolves` | PASS |
| No safe public identity forgery | `ReaderIdentity(1)` compile-fail doctest | PASS (fails to compile) |

`tests/direct_vq.rs` was updated so the reopened-reader case re-resolves the layout before constructing the executor, matching the new contract. `orient_tests.rs` now passes `reader.identity()` into the crate-private constructor.

---

## 6. Before/after evidence

The reproducible external harness is at:

`C:\Users\lucas\AppData\Local\Temp\hpsi-d15j\harness\src\main.rs`

SHA-256 `DF9FC608EE870603E1FDDE65547F3CA1244937FC7DDE245B65189B12B736C651` (4,293 bytes).

Before remediation (`before-remediation.log`, SHA-256 `CE7F648C1912EA5CBC837405FD29BB7AD823F3911D1559D769F601E0DA53A99E`):

```text
TABLE_RESOLVE=ERR embed.weight: role embedding_table is not a projection (resolved from container) and the VQ matvec layout does not apply to it; only linear_projection and conv1d_projection are admitted by the VQ kernel, so preserve it RAW or reconstruct it densely
SUBSTITUTION=OK output_matches=true
RAW_VIEW_MATVEC=OK value=4
DUPLICATE_RESOLVE=OK_FIRST_WINS
```

After remediation (`after-remediation.log`, SHA-256 `C0A15C6881A134B90F7264C95C00A6039B1FD6EB1A7206CE8517E65DBAF2A154`):

```text
TABLE_RESOLVE=ERR embed.weight: role embedding_table is not a projection (resolved from container) and the VQ matvec layout does not apply to it; only linear_projection and conv1d_projection are admitted by the VQ kernel, so preserve it RAW or reconstruct it densely
SUBSTITUTION=ERR projection layout was minted from a different reader instance; resolve it again against this reader
RAW_VIEW_MATVEC=OK value=4
DUPLICATE_RESOLVE=ERR dup.weight: user.source_tensors declares the same tensor more than once
```

The important delta is the second and fourth lines. `SUBSTITUTION` changes from accepted to rejected, and duplicate provenance changes from first-wins to an error. `RAW_VIEW_MATVEC=OK` is expected after the fix and is not a D15J-01 regression: it is the separately accepted F-1d primitive that D-15K was not authorized to remove.

---

## 7. Validation

All commands ran from `C:\Users\lucas\HPSI`. Rust used `RUSTUP_TOOLCHAIN=1.85.0-x86_64-pc-windows-msvc` and `C:\Users\lucas\.cargo\bin\cargo.exe`.

| Command | Result |
|---|---|
| `cargo test --workspace --all-targets --no-fail-fast` | **589 passed, 0 failed, 1 ignored**, 40 suites, exit 0. The ignored test is the on-demand `container_mutation_fuzz_campaign`. This is 581 + the 8 new regression tests. |
| `cargo test --workspace --doc` | **9 passed, 0 failed**, exit 0 (1 `hpsi-format`, 8 `hpsi-ops`). |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0, no warnings. |
| `cargo fmt --all -- --check` | exit 0. |
| `python -m unittest discover -s tests -p "test_*.py"` | **112 tests, OK**. |
| `python -m pytest tests -q` with `cargo` on `PATH` | **759 passed**. |
| Targeted Rust binaries: `orientation_contract`, `direct_vq`, `identity_alias_contract`, `integration_b26`, `lookup_kernel` | **132 passed, 0 failed** (60 + 11 + 16 + 24 + 21). |

Artifact hashes:

| Artifact | SHA-256 |
|---|---|
| `all-targets-rerun.log` | `FA80924FD6E0C39F7BFAB193BA63EF7FD528ABA78552F2A6F473C57F82AF37AC` |
| `doctests.log` | `86A4CCCCFA4B0233910DE024F920F3F8D09B9648FC250C0A63A29393D0476207` |
| `clippy.log` | `DDF5DD01BCF92C4A66DFC90A59F4262636A4BF07AED5CED86E648C2095C7BC72` |
| `targeted.log` | `315FAF2BDF5A9F5D92FA8B268FFDE7371CBE85BE870B8F7BC86AA231E40DAF2C` |
| `python-unittest.log` | `7FEFD9F2EC7F0A70DFDDCD915524570C8D361E58A6A946ACA5A970C0B164CC10` |
| `python-pytest-with-cargo.log` | `3E2065A7E2F93E22487C4980B7F3ED340EC6D24AC1BEF59384C6E9F3D88D22EA` |

### 7.1 Validation notes

- An initial pytest invocation without `cargo` on `PATH` produced 17 failed / 61 errors; the failing tests spawn `cargo` through Python `subprocess`, and the observed signature was `FileNotFoundError: [WinError 2]`. After prepending `C:\Users\lucas\.cargo\bin` and using the pinned toolchain, the same suite passed 759/759. No repository file changed between those runs.
- The first full-suite wrapper ended with exit 1, but its log contained no failure marker and ended mid-run. The rerun with the absolute cargo path completed all 40 suites and exited 0; only the rerun is reported as validation.
- Python 3.14.6, pytest 8.4.2 and numpy 2.5.1 were used locally. CI remains on Python 3.12.

---

## 8. Residual risks and limits

1. **Instance binding, not content binding.** A reopened reader over the same bytes is rejected and must re-resolve. This is intentional. It does not authenticate the bytes and does not implement D-15f.
2. **F-1d remains.** `VqMatrixView::new` + `matvec` and `ModelReader::read_block` are still public, unchecked low-level primitives. A safe caller can compute raw arithmetic without `resolve_vq_layout`. D-18 owns the decision to restrict, seal or re-document those primitives.
3. **`LookupLayout` remains an unprivileged public descriptor.** It is not a projection capability and has no `matvec_rows`; this was not changed.
4. **D15J-05 remains.** `EmbeddingBinding` fields are still public and the type is a report DTO, not an encapsulated proof. No public API consumes a caller-supplied binding to mint a capability.
5. **D15J-06 remains.** Workspace `unsafe_code = "forbid"` is still not inherited by crate manifests; no current unsafe path was found.
6. **Identity is process-local.** It is minted from an atomic counter and is not serialized, persisted or stable across processes. A layout cannot be used across process boundaries.
7. **Stats are shared by clones.** A cloned `ModelReader` now shares `Arc<AtomicStats>` with its source. This is required for a truthful clone of one opened reader; callers must treat the clone's counters as the same counters, not as an independent snapshot.
8. **Duplicate rule scope.** `ensure_unique_provenance` rejects all non-empty duplicate names, including duplicates unrelated to the requested tensor. This is deliberately stronger than first-match selection and matches the audit's ambiguity rule.

None of these residual risks is a D15J-01 recurrence. The cross-reader substitution is rejected before payload read.

---

## 9. Recommendations not implemented

- **D15J-05:** make `EmbeddingBinding` fields private with getters, or rename/document it explicitly as a report DTO. Do not treat it as a capability.
- **D15J-06:** add `[lints] workspace = true` (or an equivalent per-crate inheritance) so `unsafe_code = "forbid"` actually applies.
- **F-1d / D-18:** decide whether `VqMatrixView`, `matvec` and `read_block` should be sealed behind a validated capability, hidden from the public API, or kept as documented raw primitives. D-15K does not remove them.
- **D-15f:** content binding remains a separate decision. Reader identity must not be presented as a content digest.
- **Independent review:** rerun the external harness, attempt a safe `ReaderIdentity` forgery, attempt a duplicate-name alias with a non-requested tensor, and inspect the CI doctest step on all three matrix OSes.

---

## 10. B3.6 status

**B3.6 remains blocked.** This remediation does not grant `PASS`, does not close D-15J, and does not authorize the next gate. A new independent audit must verify D15J-01 through D15J-04 against the commits above and must decide whether the D-15J verdict can change.

---

## 11. Verdict basis

`REMEDIATED_PENDING_INDEPENDENT_REVIEW` is the strongest supportable claim:

- the P1 cross-reader substitution is rejected before payload read, with A/A and clone acceptance preserved;
- duplicate provenance is rejected before selection with the audit's wording;
- live documentation no longer claims absolute isolation and registers F-1d;
- CI now runs the compile-fail doctests;
- the full Rust suite, doctests, clippy, formatting, Python unittest, pytest and targeted contract binaries all pass;
- the before/after harness shows the exact behavioral change.

It is not `PASS_WITH_RESTRICTIONS` because no independent reviewer has confirmed the fix. It is not `CHANGES_REQUIRED` on current evidence because no in-scope failure remains. It is not `BLOCKED_EVIDENCE` because the evidence is reproducible from the repository and the harness.

D-15J remains `CHANGES_REQUIRED`; D-15K is remediation evidence only.
