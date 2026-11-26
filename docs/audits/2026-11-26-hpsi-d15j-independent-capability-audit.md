# D-15J - Independent capability audit (LookupLayout / ProjectionLayout and executors)

**Status:** `CHANGES_REQUIRED`

**Audit date:** 2026-11-26
**Repository:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Initial audited HEAD:** `adeec153a62a368ad8430faa8381dbf20a8748f1`
**Final audited code HEAD:** `adeec153a62a368ad8430faa8381dbf20a8748f1` (no code commit was made by this audit)

> This is an independent, adversarial audit. It is not an implementation, a fix, or an approval of B3.6.
> No code, test, workflow, contract, fixture, checkpoint, dependency or model was changed.
> The only repository write is this documentary file.

---

## 1. Verdict

`CHANGES_REQUIRED`.

The types, the two executors and the public constructor surface pass most of the narrow D-15a-D-15d separation checks: there is no conversion from `LookupLayout` to `ProjectionLayout`, no public `ProjectionLayout` constructor, no `matvec_rows` on `LookupExecutor`, no mixed executor, and the old public types are gone. The eight doctests and twelve external compile probes confirm those facts.

The audit nevertheless found a **P1 public-safe capability-transfer defect** and a **P2 contradictory-provenance ambiguity**:

1. A `ProjectionLayout` obtained from container A is accepted by `ProjectionExecutor::new(&reader_B, layout)` when B uses the same codebook/index tensor ids and dimensions. B can be an `embedding_table` whose own `resolve_vq_layout(B, ...)` refuses to mint a projection layout. The executor then runs matvec over B and produces the same numbers as the projection path. The layout is a geometry descriptor, not a capability bound to the source it was audited from.
2. `resolve_vq_pair` selects the first matching `user.source_tensors` entry and never rejects duplicate names. A container that declares the same tensor first as `linear_projection` and then as `embedding_table` mints a projection layout successfully, while `audit_container` separately calls the duplicate ambiguous. The resolver and the audit disagree.

Both are reachable through safe public Rust and are reproduced in the external harness. Neither requires unsafe code, a forged struct literal, a conversion trait, or a new public constructor. The result contradicts the live guarantee in `docs/orientation-policy.md:68-73` ("An indexed table never enters the matvec path ... never through `ProjectionLayout`") and the constructor contract in `crates/hpsi-ops/src/vq.rs:1927-1931` ("minted only by resolve_vq_layout after provenance, role, orientation and selector-stream validation").

The D-15I approval act itself remains valid, but the later implementation cannot receive the `IMPLEMENTED_AND_VALIDATED` verdict under D-15I §9: criterion 5 (F-1d documented as a residual) is unmet, and the source-binding claim is false. The documentary record is also incomplete: D-15I §3 item 8 required the live documentation to register the F-1d kernel boundary, but no live document mentions F-1d; the only mentions are the historical D-15/D-15G/D-15I audit files.

`PASS_WITH_RESTRICTIONS` would understate the P1 finding. `BLOCKED_EVIDENCE` is not appropriate: the defects are reproducible with the available public API. `CHANGES_REQUIRED` is the verdict.

---

## 2. Gate and working-tree discipline

| Check | Observed | Result |
|---|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | PASS |
| Initial HEAD | `adeec153a62a368ad8430faa8381dbf20a8748f1` | PASS |
| D-15G commit present | `d3849a9` (680-line docket) | PASS |
| D-15I approval commit present | `f29178e` (284-line approval) | PASS |
| D-15I implementation commit present | `c7b69e2` (17 files, +806/-365) | PASS |
| D-15I live-doc commit present | `6c9746f` (4 files, +8/-7) | PASS |
| D-15I reference commit present | `adeec15` (3 files, +5/-5) | PASS |
| Index before audit | no staged paths; `git diff --cached` empty | PASS |
| Tracked tree before audit | no tracked modifications; `git diff` empty | PASS |
| D-15I report integrity | SHA-256 `2a8c68b6668373e3b2278d5819d135140cfeb611aa0ad6db2d53c36a899095df` (14,759 bytes) | PASS |
| Untracked inventory, gate | 73 report entries (the figure recorded at the initial gate) | PASS at gate |
| Untracked inventory, close | 71 `git status --short` entries; 8,981 files under untracked directories | **PARTIAL, see below** |
| Tracked tree at close | no tracked modifications | PASS |

### 2.1 Untracked inventory caveat

At the initial gate the canonical untracked inventory was recorded as **73 status entries**. At audit close `git status --short` reports **71** entries. No command in this audit used `git add`, `git reset`, `git clean`, `git restore`, `git checkout`, a delete, or a move. No tracked path changed, the index remained empty until the documentary commit, and the reflog shows only the pre-existing D-15I commits. The audit's scratch artifacts were created under `C:\Users\lucas\AppData\Local\Temp\hpsi-d15j`, outside the worktree.

The two-entry delta is therefore not explained by an audit write, but it is also not silently declared harmless. The inventory is reported as **initial 73 / close 71**, with the discrepancy visible. The existing 71 entries were not modified, moved or removed. The historical `.tmp-phase4` files `RELATORIO-FASE-4.3.md` through `RELATORIO-FASE-4.7.md` are tracked (commit `17b038a`) and are not part of the untracked count.

No `git add -A`, no path-wide staging and no repository configuration change was used.

---

## 3. Method and evidence base

### 3.1 Static review

Files read in full or in the cited ranges:

- `crates/hpsi-ops/src/vq.rs` (capability layouts, `PreparedVq`, both executors, raw view, selector arithmetic)
- `crates/hpsi-ops/src/orientation.rs` (provenance parsing, `TensorIndex`, `audit_container`, `resolve_vq_pair`, `resolve_vq_layout`, `resolve_vq_lookup_pair`)
- `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs` (`Document::entry`, `Entry.aliases`)
- `crates/hpsi-ops/src/integration.rs` (`CheckpointIdentity`, `EmbeddingBinding`, `verify`, `open_source`, `embedding_executor`)
- `crates/hpsi-format/src/reader.rs` (`read_block`, `read_block_into`)
- `docs/orientation-policy.md`, `README.md`, `docs/audits/2026-11-24-hpsi-d15i-owner-approval.md`, historical D-15/D-15G audits
- `.github/workflows/ci.yml`, workspace and crate `Cargo.toml` files

### 3.2 Dynamic and adversarial evidence

All dynamic work was non-destructive, used no network, downloaded no checkpoint/dependency/model, and did not modify fixtures or tests.

| Artifact | Location | SHA-256 |
|---|---|---|
| D-15I approval report | `docs/audits/2026-11-24-hpsi-d15i-owner-approval.md` | `2A8C68B6668373E3B2278D5819D135140CFEB611AA0AD6DB2D53C36A899095DF` |
| Audited `vq.rs` | `crates/hpsi-ops/src/vq.rs` | `FEAFE036D71975C430C2A218C4B05ACF6543CEAB4BF10A0D8956343AE6723B54` |
| Audited `orientation.rs` | `crates/hpsi-ops/src/orientation.rs` | `4C381F21533B7003F2AAB4BF4D061817525692261A164FE9A26EF950E690003F` |
| Audited `integration.rs` | `crates/hpsi-ops/src/integration.rs` | `BDFB7D3CD06B1A020D2BD4AA9DFF2D3C875B7060D2DE813F15C5C608EB21723B` |
| Live policy doc | `docs/orientation-policy.md` | `B20546A1F8244365C6DF65EDB9BB26C9719627B06E2DD7AA10124D76AD709F62` |
| CI workflow | `.github/workflows/ci.yml` | `B0611D19B3B748347476373365232C170FCB5CE24C714E00D53C7D7FE7F98C3E` |
| Harness source | `%TEMP%\hpsi-d15j\harness\src\main.rs` | `DF9FC608EE870603E1FDDE65547F3CA1244937FC7DDE245B65189B12B736C651` |
| Workspace test log | `%TEMP%\hpsi-d15j\workspace-tests.log` | `449FF2BF887A438A45E5FE03B20BBD65A8283E3BFA07767A581BDD258D1471A6` |
| Doctest log | `%TEMP%\hpsi-d15j\doctests.log` | `F7406E12CE990F9F79FD5266DF02517FBCDBFF9992DC74E09FFDB7A63A3AA6D3` |
| Pytest log (cargo on PATH) | `%TEMP%\hpsi-d15j\python-pytest2.log` | `1E4E846523E2BE8A8C328C17D18246724F2658F94B775EF191EC11582851F185` |

The adversarial harness is an external Cargo crate with path dependencies on `crates/hpsi-ops` and `crates/hpsi-format`. It uses only public APIs. The twelve compile probes were compiled with `rustc --edition 2024` against the workspace rlibs and the matching dependency rlibs.

---

## 4. Public call graph

### 4.1 Projection path

```text
resolve_vq_layout(reader, name, facts, allow_unverified)
  -> resolve_vq_pair(reader, name, facts, Projection { allow_unverified })
       -> provenance_entries(reader)                    // raw user.source_tensors
       -> entries.iter().find(name)                     // first match wins
       -> audit_entry(TensorIndex, entry, facts)        // physical + orientation audit
       -> role gate: only linear_projection / conv1d_projection
       -> assurance gate: unless allow_unverified
       -> locate <name>.hpsi_vq.codebook / .indices
       -> ResolvedVqPair { codebook_tensor_id, indices_tensor_id, rows, cols, ... }
  -> ProjectionLayout::new(ids, rows, cols, codebook_count)   // pub(crate)
  -> ResolvedVqTensor { layout, facts }

ProjectionExecutor::new(reader, layout)
  -> layout.geometry()
  -> PreparedVq::new(reader, geometry)                 // ids, dtype, rank, dimensions, stream
       -> reader.tensor(codebook_id), reader.tensor(indices_id)
       -> selector arithmetic / block partition
  -> ProjectionExecutor

ProjectionExecutor::matvec_rows(input, first_row, output)
  -> PreparedVq::matvec_rows(...)                      // matvec kernel

matvec_hpsi_rows(reader, layout, input, first_row, output)
  -> ProjectionExecutor::new(reader, layout)?.matvec_rows(...)
```

`ProjectionLayout` is `Copy` and carries only `codebook_tensor_id`, `indices_tensor_id`, `rows`, `cols` and `codebook_count` (`vq.rs:1390-1397`). It carries no reader identity, source fingerprint, provenance digest or container digest. `ProjectionExecutor::new` (`vq.rs:1941-1945`) does not re-run the provenance/role/assurance checks; it only prepares geometry from the ids in the layout.

### 4.2 Lookup path

```text
LookupLayout::new(ids, rows, cols, codebook_count)      // public, no validation
  -> LookupExecutor::new(reader, layout)                // geometry only
  -> LookupExecutor::lookup_rows(rows, output)          // row decode

lookup_hpsi_rows(reader, layout, rows, output)
  -> LookupExecutor::new(reader, layout)?.lookup_rows(...)

Verified path:
ExperimentalIntegration::open_source(...)
  -> parse(document)
  -> CheckpointIdentity::read(...) + require(expectation)
  -> SafeLoader::load_measured(...)
  -> ModelReader::open(source, ...)
  -> EmbeddingBinding::verify(&reader, &document, &identity, EMBEDDING_TABLE, &limits)
       -> Document::entry(name)
       -> require_table_entry(class=embedding_matrix, role embedding_table, axis 0, dtype != U8, sha present)
       -> resolve_vq_lookup_pair(reader, name)         // pub(crate), no projection role gate
            -> resolve_vq_pair(..., VqAdmission::Lookup)
       -> require_quantized, require_shapes_agree, require_lookup_orientation
       -> selector_bytes(...), config vocab/hidden checks
       -> read_payload(codebook), read_payload(indices), digest_hex(...)
  -> LookupExecutor::new(&reader, binding.lookup_layout())   // construction smoke test
  -> ExperimentalIntegration { binding, reader, ... }

ExperimentalIntegration::embedding_executor()
  -> LookupExecutor::new(&self.reader, self.binding.lookup_layout())

ExperimentalIntegration::lookup_embeddings(rows)
  -> embedding_executor()?.lookup_rows(...)
```

`EmbeddingBinding::lookup_layout` is `pub(crate)` (`integration.rs:507-515`). `ExperimentalIntegration::embedding_executor` borrows `self.reader` (`integration.rs:1291-1299`), so a `LookupExecutor` built from a different container cannot be returned by that method. There is no public getter that returns either layout.

### 4.3 Raw kernel path (F-1d, accepted residual)

```text
ModelReader::read_block(tensor_id, block_id)      // reader.rs:205, public raw bytes
  -> VqMatrixView::new(rows, cols, k, codebook, packed_indices)   // vq.rs:1125, public
       -> VqMatrixView::matvec(input, output)     // vq.rs:1170, public
```

`VqMatrixView::new` validates shape, codebook values, packed stream length and the unused nibble. It does not require a layout, provenance, role or orientation. This is the F-1d boundary that D-15e accepted and D-18 is reserved to harden. It is not a conversion from `LookupLayout`; it is a separate public primitive of Feature 002.

---

## 5. Audit A - type separation, conversions, traits, fields

| Guarantee | Evidence | Result |
|---|---|---|
| `ProjectionLayout` fields are private | `vq.rs:1390-1397`; all five fields have no `pub` | PASS |
| External struct literal fails | external probe case 1: five `E0451` errors (`codebook_tensor_id` ... `codebook_count` are private) | PASS |
| No public `ProjectionLayout` constructor | `ProjectionLayout::new` is `pub(crate)` (`vq.rs:1405-1419`); external probe case 11: `E0624` | PASS |
| No `From`/`Into`/`TryFrom`/`AsRef`/`Deref` conversion between layouts | no such impls in `vq.rs`; external cases 2, 3 and 9 fail with `E0277`/`E0308` | PASS |
| No `Default` construction | external case 12: `E0277` (`ProjectionLayout: Default` not satisfied) | PASS |
| `LookupLayout` is deliberately a public unvalidated descriptor | `vq.rs:1457-1464`, `1496-1510`; no role/orientation check; documented as unprivileged | PASS as designed |
| No conversion from raw view or raw block to `ProjectionLayout` | external cases 4 and 5: `E0277` (`From<VqMatrixView>` / `From<Vec<u8>>` not satisfied) | PASS |
| `PreparedVq` is private | `vq.rs:1566-1583`; only package-private; no accessor returns it | PASS |
| `ProjectionExecutor` has no lookup accessor | `vq.rs:1935-1956`; only `new` and `matvec_rows` are public | PASS |
| `LookupExecutor` has no matvec | `vq.rs:1965-1986`; external case 8: `E0599` no method `matvec_rows` on `&LookupExecutor` | PASS |
| No mixed executor constructor | external cases 9 and 10: `E0308` (expected `ProjectionLayout`, found `LookupLayout`; and vice versa) | PASS |
| Old public types are absent | external case 6: `E0432` unresolved `HpsiVqExecutor` / `HpsiVqLayout`; source inventory has no such types | PASS |
| `EmbeddingBinding` does not expose a projection layout | external case 7: `E0599` no method `layout` on `&EmbeddingBinding`; `lookup_layout` is `pub(crate)` | PASS |
| `EmbeddingBinding` fields are encapsulated | all fields at `integration.rs:470-500` are `pub` | **PARTIAL (P3, D15J-05)** |

Derives on the two layouts are exactly `Debug, Clone, Copy, PartialEq, Eq`; there is no serde derive, no `Default`, and no conversion trait. `Copy` permits duplication of a valid capability but does not mint a new one; the P1 finding is about source binding, not about duplication.

The only public constructor of `ProjectionLayout` is the `pub(crate) fn new` called by `resolve_vq_layout` (`orientation.rs:2581-2588`). The type-level story is therefore sound for **minting**. The defect is that the resulting value is not bound to the reader that was audited.

---

## 6. Audit B - executor construction and use paths

| Check | Evidence | Result |
|---|---|---|
| `ProjectionExecutor::new` requires `ProjectionLayout` | `vq.rs:1941` | PASS |
| `LookupExecutor::new` requires `LookupLayout` | `vq.rs:1971` | PASS |
| `LookupExecutor` has no `matvec_rows` or equivalent | source inventory; external case 8 | PASS |
| `ProjectionExecutor` is not constructible from `LookupLayout` | external case 9 `E0308` | PASS |
| `LookupExecutor` is not constructible from `ProjectionLayout` | external case 10 `E0308` | PASS |
| No public accessor exchanges one layout for the other | source inventory; `lookup_layout` is `pub(crate)`; external case 7 | PASS |
| A projection layout is bound to the reader/container that was audited | `ProjectionExecutor::new` accepts `(reader, layout)` with no reader/layout identity check; `PreparedVq::new` only checks ids/dtype/rank/dims | **FAIL (D15J-01)** |
| `matvec_hpsi_rows` has the same boundary | `vq.rs:1990-1998` forwards directly to `ProjectionExecutor::new` | **FAIL (D15J-01)** |
| `LookupExecutor::new` accepts a public unvalidated `LookupLayout` | `vq.rs:1496`, `1971`; documented as unprivileged | PASS with restriction |
| Verified lookup construction goes through `EmbeddingBinding::verify` | `integration.rs:1187-1195`, `1291-1299`; `resolve_vq_lookup_pair` is `pub(crate)` and has one consumer | PASS |

### 6.1 P1 reproduction: projection capability transfer

Harness source: `%TEMP%\hpsi-d15j\harness\src\main.rs` (SHA-256 `DF9FC608...`). The harness writes two containers with the same writer/tensor order, so both pairs have codebook tensor id `0` and index tensor id `1`, both `16 x 16`, one codebook, and the same packed selector bytes:

- A: `proj.weight`, role `linear_projection`, orientation `linear_out_in`; `resolve_vq_layout(&ra, "proj.weight", None, true)` succeeds and yields `layout`.
- B: `embed.weight`, role `embedding_table`, `index_axis: 0`, same ids and shape; `resolve_vq_layout(&rb, "embed.weight", None, true)` refuses.
- The harness then calls `ProjectionExecutor::new(&rb, layout)` and `matvec_rows` with the same input.

Observed:

```text
TABLE_RESOLVE=ERR embed.weight: role embedding_table is not a projection (resolved from container) and the VQ matvec layout does not apply to it; only linear_projection and conv1d_projection are admitted by the VQ kernel, so preserve it RAW or reconstruct it densely
SUBSTITUTION=OK output_matches=true
```

Call path:

```text
resolve_vq_layout(&reader_A, "proj.weight", None, true)
  -> ProjectionLayout { codebook_tensor_id: 0, indices_tensor_id: 1, rows: 16, cols: 16, codebook_count: 1 }
ProjectionExecutor::new(&reader_B, layout)
  -> PreparedVq::new(&reader_B, layout.geometry())
       -> reader_B.tensor(0), reader_B.tensor(1)   // ids happen to match
       -> dtype/rank/dimensions/selector stream checks pass
  -> executor.matvec_rows(input, 0, &mut out)
       -> PreparedVq::matvec_rows(...)
```

`PreparedVq::new` (`vq.rs:1586-1723`) checks that the codebook is `F32` rank 3 with dimensions `[codebook_count, 16, 8]`, that the indices are `Opaque` rank 1 with the expected byte length, and that the selector stream partitions into blocks. It does not inspect B's `user.source_tensors`, role, orientation, assurance or document. The layout's ids are the only link to B, and matching ids are normal for containers written by the same writer or for two checkpoints with the same tensor order.

This is not a type conversion. It is a **capability reuse across readers**. The contract says the capability is minted after provenance/role/orientation validation; it is, but only for A. The consumer cannot tell which reader the validation belonged to. A public caller can therefore direct an `embedding_table` into matvec, which is exactly the outcome `docs/orientation-policy.md:68-73` says never happens.

Impact:

- A table can be multiplied through the privileged path, producing numbers that are mathematically a matvec but semantically the wrong operation for a lookup table.
- The role gate and the assurance gate are bypassed for B without any error.
- The result is deterministic and can silently match a legitimate projection path when A and B share payload bytes, so tests that compare outputs do not reveal the substitution.
- The defect is reachable through safe public APIs, with no unsafe, no struct literal and no conversion trait.

Preconditions: the caller has a valid `ProjectionLayout` from A (public `resolve_vq_layout`), and B uses the same codebook/index ids and dimensions. The second condition is not exotic: the writer assigns ids in tensor order, and two containers with the same layout can collide. It is not necessary that B be malicious; an accidental container mix-up is enough.

Recommended correction (not implemented): bind the layout to the source, for example a reader/container fingerprint or an audited-pair token checked by `ProjectionExecutor::new`; or have `ProjectionExecutor::new` re-run the provenance/role/assurance checks for the supplied reader and layout ids. A lifetime tie alone would not help because both readers can outlive the layout; a source identity is required.

### 6.2 Positive executor evidence

The legitimate paths remain green: workspace tests exercise `ProjectionExecutor`/`matvec_rows` and `LookupExecutor`/`lookup_rows` over the committed fixtures, and the external positive probe (`positive.rs`) compiles and runs `LookupLayout::new(1, 2, 4, 8, 1)` with `rows() == 4`. The P1 defect is not a claim that the normal path is broken; it is a claim that the normal path is not the only path.

---

## 7. Audit C - resolvers and binding

| Check | Evidence | Result |
|---|---|---|
| `resolve_vq_layout` admits only projection roles | `orientation.rs:2635-2665`; positive policy, `linear_projection`/`conv1d_projection`; `embedding_table` and `other` refused; `unknown` falls through | PASS for the source container |
| `allow_unverified` cannot bypass an explicit non-projection role | harness calls `resolve_vq_layout(&rb, "embed.weight", None, true)`; still `TABLE_RESOLVE=ERR` for `embedding_table` | PASS |
| `allow_unverified` admits `unknown`/absent assurance by design | `orientation.rs:2672-2685`; `unknown_is_a_state_not_an_admission` and role tests; documented explicit acceptance | PASS as designed (residual) |
| `resolve_vq_layout` output is tied to the audited reader | layout carries ids/geometry only; `ProjectionExecutor::new` does not bind reader | **FAIL (D15J-01)** |
| Duplicate provenance names are rejected by the resolver | `resolve_vq_pair` uses `entries.iter().find(...)` (`orientation.rs:2618-2625`); first match wins; no duplicate check | **FAIL (D15J-02)** |
| `audit_container` rejects duplicate provenance names | `orientation.rs:2384-2388` | PASS, but inconsistent with resolver |
| Contradictory metadata cannot silently choose a role | duplicate first `linear_projection`, second `embedding_table` -> `resolve_vq_layout` succeeds | **FAIL (D15J-02)** |
| `resolve_vq_lookup_pair` is not a public lookup resolver | `pub(crate)` (`orientation.rs:2600-2605`); only consumer `integration.rs:543` | PASS |
| Binding checks document class, role, axis, dtype and sha presence | `require_table_entry` (`integration.rs:744-794`) | PASS |
| Binding checks container disposition, declared shape and logical shape | `require_quantized`, `require_shapes_agree` (`integration.rs:796-844`) | PASS |
| Binding checks lookup orientation | `require_lookup_orientation` (`integration.rs:846-863`) allows only `linear_out_in` | PASS |
| Binding checks config vocab/hidden dimensions | `integration.rs:591-614` | PASS |
| Binding checks codebook/index descriptors and selector bytes | `integration.rs:615-687`, `selector_bytes` | PASS |
| Binding validates the document's `entry.sha256` value against payload | only presence is checked at `integration.rs:786-792`; `declared_source_sha256` is recorded at `671-700`; no comparison | **PARTIAL (explicitly declared, D15J-05/F matrix)** |
| Binding binds document to container bytes cryptographically | no container digest; `open_source` caller-provided; `declared_source_sha256` is declared, not recomputed | **PARTIAL (documented limit)** |
| Aliases can inject a contradictory role into `resolve_vq_pair` | resolver compares `entry.name` only (`orientation.rs:2620`); `Document::entry` also matches name only (`schema.rs:253-256`); aliases are not consulted | PASS (fails closed; alias lookup is not a resolver path) |

### 7.1 P2 reproduction: duplicate provenance, first wins

The same harness writes a container with two `user.source_tensors` entries named `dup.weight`:

1. first: `linear_projection`, no `index_axis`;
2. second: `embedding_table`, `index_axis: 0`.

Both entries are valid independently, and the container has the same codebook/index pair. Observed:

```text
DUPLICATE_RESOLVE=OK_FIRST_WINS
```

`resolve_vq_pair` finds the first entry and never sees the second. The role gate therefore evaluates `linear_projection` and mints a `ProjectionLayout`. `audit_container` would reject the same container at `orientation.rs:2384-2388` as "declares the same tensor more than once". Two code paths disagree about whether the metadata is ambiguous.

Impact: an attacker or a buggy producer can put a contradictory declaration in a container and have the privileged resolver honor the first occurrence. The audit tool reports the container as invalid, but the executor path does not. Severity is P2 rather than P1 because it requires a malformed/contradictory container and does not by itself cross readers; it is nevertheless a direct bypass of the role gate's intent and a consistency defect.

Recommended correction (not implemented): reject duplicate names in `resolve_vq_pair` before selecting an entry, using the same `described`/`HashSet` rule as `audit_container`, or derive both from one shared provenance index. The error should name the tensor and say the provenance is ambiguous.

### 7.2 `unknown` and `allow_unverified`

`allow_unverified=true` is an explicit owner-approved acceptance mechanism. It permits a tensor whose orientation assurance is not confirmed (for example a square matrix with no architecture facts) to be minted anyway. It does **not** turn `embedding_table` or `other` into a projection: the role gate at `2635-2665` runs before the assurance gate and is independent of the flag. The harness confirms this with `embedding_table` and `true`.

This is a residual risk, not a finding: callers who pass `allow_unverified=true` accept the orientation without architectural confirmation. The audit matrix marks it `PASS as designed` and records the residual under section 12.

### 7.3 `EmbeddingBinding` verification order

`EmbeddingBinding::verify` (`integration.rs:522-707`) checks, in order:

1. document entry exists, class `embedding_matrix`, role token `embedding_table`, `index_axis == 0`, dtype not `U8`, and a `sha256` field is present;
2. provenance pair via `resolve_vq_lookup_pair`, disposition `quantize_vq`, source/logical shape agreement, lookup orientation `linear_out_in`;
3. layout rows/cols against document shape, row-addressable selector arithmetic, config `vocab_size`/`hidden_size`;
4. codebook `F32` rank 3 `[k, 16, 8]`, indices `Opaque` rank 1 exact bytes;
5. payload lengths, then SHA-256 of both payloads; `declared_source_sha256` is copied from the document, not verified.

The order is sound for a **trusted document + trusted reader** pair. It does not turn the document into a signature over the container, and it does not turn the declared source digest into a recomputed source digest. Those limits are stated in the binding doc (`integration.rs:448-468`, `481-483`) and are not overclaimed there.

---

## 8. Audit D - F-1d raw kernel boundary

| Check | Evidence | Result |
|---|---|---|
| `VqMatrixView::new` is public and needs no layout | `vq.rs:1114-1168` | Reachable |
| `VqMatrixView::matvec` is public | `vq.rs:1170-1224` | Reachable |
| `ModelReader::read_block` / `read_block_into` are public | `reader.rs:187`, `205` | Reachable |
| Raw path can compute matvec without `ProjectionLayout` | harness: `RAW_VIEW_MATVEC=OK value=4` | Reproduced |
| Raw view/block can be converted into `ProjectionLayout` | external cases 4 and 5 fail `E0277`; no conversion in source | PASS (no conversion) |
| D-15e acceptance still matches behavior | `VqMatrixView::new` and `read_block` remain public; no restriction was implemented | PASS as accepted residual |
| Live documentation registers F-1d | no live doc mentions F-1d; grep finds only historical D-15/D-15G/D-15I audits | **FAIL (D15J-03)** |
| Live documentation avoids absolute isolation claims | `docs/orientation-policy.md:68-73` says "never"; `vq.rs:1927-1931` says only after provenance/role/orientation validation | **FAIL (D15J-03)** |

### 8.1 Reproduction

```text
let raw_codebook = vec![0.25_f32; 16 * 8];
let raw_indices = vec![0_u8; 1];
let view = VqMatrixView::new(1, 16, 1, &raw_codebook, &raw_indices).unwrap();
view.matvec(&input, &mut raw_out).unwrap();
```

Observed: `RAW_VIEW_MATVEC=OK value=4`. The view validates that the codebook has 128 finite values, the selector stream has the expected one byte, the unused nibble is zero, and the dimensions are valid. It knows nothing about role, provenance, orientation or the container. `ModelReader::read_block` can supply the raw bytes to such a view.

This is precisely the residual D-15e accepted: the typed separation covers the layout-mediated path, not the raw primitive. It is not a new defect and it is not a `LookupLayout` conversion. It remains outside the D-15J fix scope; hardening is D-18.

### 8.2 Documentation consequence

D-15I §3 item 8 is: "registrar, na documentacao viva, a fronteira de kernel de F-1d e a quebra de API publica, sem declarar isolamento absoluto." The implementation commit `c7b69e2` and the live-doc commit `6c9746f` did not add F-1d to a live document. The only F-1d text is in `docs/audits/2026-11-24-hpsi-d15-capability-api-decision.md`, `...-d15g-owner-decision-docket.md` and `...-d15i-owner-approval.md`, all historical audit records. This is a documentation failure, not a code failure.

Moreover, `docs/orientation-policy.md:68-73` states an absolute rule ("An indexed table never enters the matvec path ... never through `ProjectionLayout`"). With D15J-01 that sentence is false for a public-safe caller, and with F-1d a raw view can compute matvec without any layout. The sentence must be narrowed to the layout-mediated path, or the P1 defect must be fixed.

---

## 9. Audit E - doctests and CI

### 9.1 Doctest inventory

There are eight `compile_fail` doctests and no positive Rust doctest in `vq.rs`:

| Fence line | Intent | External probe | Observed error |
|---|---|---|---|
| 1323 | `ProjectionLayout` struct literal | case 1 | `E0451` x5 (private fields) |
| 1337 | `LookupLayout -> ProjectionLayout` via `Into` | case 2 | `E0277` (`From<LookupLayout>` not satisfied) |
| 1347 | function requires `ProjectionLayout`, passed `LookupLayout` | case 3 | `E0308` (expected `ProjectionLayout`, found `LookupLayout`) |
| 1360 | `VqMatrixView -> ProjectionLayout` via `Into` | case 4 | `E0277` (`From<VqMatrixView>` not satisfied) |
| 1367 | `Vec<u8> -> ProjectionLayout` via `Into` | case 5 | `E0277` (`From<Vec<u8>>` not satisfied) |
| 1377 | old `HpsiVqExecutor`/`HpsiVqLayout` | case 6 | `E0432` unresolved imports |
| 1383 | `EmbeddingBinding::layout()` | case 7 | `E0599` no method `layout` |
| 1470 | `LookupExecutor::matvec_rows` | case 8 | `E0599` no method `matvec_rows` |

`cargo test --workspace --doc` ran in `hpsi-ops`: **8 passed, 0 failed, 0 ignored**, 43.25 s. The other crates have 0 doc tests. All eight failures are the intended compile failures, not incidental parser or import failures. External probes 9-12 add the cross-executor and `Default` checks:

| Probe | Code | Observed |
|---|---|---|
| 9 | `ProjectionExecutor::new(reader, lookup)` | `E0308` expected `ProjectionLayout`, found `LookupLayout` |
| 10 | `LookupExecutor::new(reader, projection)` | `E0308` expected `LookupLayout`, found `ProjectionLayout` |
| 11 | `ProjectionLayout::new(...)` externally | `E0624` associated function is private |
| 12 | `ProjectionLayout::default()` | `E0277` `Default` not satisfied |

The positive external snippet (`LookupLayout::new(1, 2, 4, 8, 1)`, `rows() == 4`) compiles and exits 0.

### 9.2 CI omission

`.github/workflows/ci.yml:64-65` runs only:

```text
cargo test --workspace --all-targets
```

The workspace test log contains no `Doc-tests` section. The eight compile-fail guarantees are therefore not exercised by CI. They were run locally with `cargo test --workspace --doc`; a future edit can break them without CI noticing.

**Recommendation (not implemented):** add a step to the existing `rust` job:

```text
- name: Run doctests
  run: cargo test --workspace --doc
```

No workflow file was edited by this audit.

---

## 10. Audit F - content binding and guarantee matrix

The matrix deliberately separates what the code proves from what the documentation merely declares. "PASS" means the stated guarantee is supported for the stated scope; it does not mean every stronger reading is true.

| # | Guarantee | Result | Evidence and exact limit |
|---|---|---|---|
| F1 | Lookup capability cannot become projection by type conversion | PASS | no `From`/`Into`/`TryFrom`/`AsRef`/`Deref`; external cases 2-5; `LookupExecutor` has no matvec |
| F2 | Projection capability cannot be minted from a public constructor | PASS | `ProjectionLayout::new` is `pub(crate)`; external case 11 `E0624`; struct literal `E0451` |
| F3 | Projection capability is minted only after provenance/role/orientation checks | PASS for minting; **FAIL for use** | `resolve_vq_layout` checks A; D15J-01 lets the resulting layout be used on B without checks |
| F4 | A lookup layout cannot be passed to projection executor | PASS | external case 9 `E0308` |
| F5 | Lookup is unprivileged and does not expose matvec | PASS | `LookupExecutor` only `lookup_rows`; external case 8 `E0599` |
| F6 | Verified lookup is only reached through the binding | PASS | `resolve_vq_lookup_pair` is `pub(crate)`; one consumer at `integration.rs:543`; `embedding_executor` borrows `self.reader` |
| F7 | Document role/axis/class/dtype checks are enforced before lookup | PASS | `require_table_entry` `integration.rs:744-794` |
| F8 | Document identity is pinned | PASS | `CheckpointIdentity::read` validates config bytes against the document; `require` compares model id, revision, fingerprint, class, model_type (`integration.rs:295-423`) |
| F9 | Container identity is bound to the document | **PARTIAL** | `open_source` accepts a caller `Arc<dyn RandomAccessSource>`; `ContainerSnapshot::CallerProvided`; no container digest; `open_path` owns bytes and can snapshot/digest. `EmbeddingBinding` records declared and payload digests but does not compute a container identity for `open_source`. |
| F10 | Payload integrity is measured | PASS | codebook and index SHA-256 at `integration.rs:671-700`; `confirm_digests` re-reads and compares (`709-741`) |
| F11 | Document's declared source digest is verified against payload | **NO CLAIM / PARTIAL** | `entry.sha256` presence only (`786-792`); `declared_source_sha256` is recorded (`700`), explicitly "recomputed by nobody in this path" (`481-483`). This is correct restraint, not a hidden check. |
| F12 | Original checkpoint identity is proven | **NOT_TESTED / NOT CLAIMED** | the VQ container has no dense tensor to hash; the binding names the declared source digest but cannot recompute the original dense checkpoint. No model/checkpoint was downloaded. |
| F13 | Architectural fidelity is proven | **PARTIAL** | role/class/axis/shape/orientation and physical pair are checked; numeric reconstruction quality is a separate VQ property, not established here |
| F14 | Functional fidelity is proven | **NOT_TESTED** | no comparison against a dense reference checkpoint or end-to-end model output in this audit |
| F15 | Content is not bound to capability (D-15f) | PASS | layout has no digest field; identity remains a consumer/binding concern; D-15I D-15f approval preserved |
| F16 | Live docs do not overclaim | **FAIL** | `orientation-policy.md:68-73`; `vq.rs:1927-1931`; F-1d absent from live docs |

### 10.1 What the binding proves

For a trusted document and a trusted reader, `EmbeddingBinding` proves the structural contract: the document classifies the tensor as an embedding matrix, the role is `embedding_table`, axis 0 is indexed, shape and orientation agree, the physical codebook/selector pair is row-addressable, and the bytes consumed hash to the recorded payload digests. That is a meaningful and correctly documented boundary.

It does **not** prove: the container bytes are the document's declared source; the original dense checkpoint is the source; the table's numerical content matches a reference; or the projection capability is bound to the reader. Those are separate guarantees. The report should not attribute them to D-15f.

### 10.2 `D-15f` restraint

The D-15f decision was to **not** bind content to the capability in this phase. The code follows that decision: neither layout carries a digest or a reader identity. The correct consequence is that capability separation is a type/shape guarantee, not a content-authentication guarantee. D15J-01 is not a violation of D-15f; it is a violation of the **source-binding** assumption that the capability is used only on the audited reader, which D-15f did not address.

---

## 11. Findings

### D15J-01 - Projection capability is transferable across readers (P1, FAIL)

**Severity:** P1
**Status:** FAIL
**Files/functions:** `crates/hpsi-ops/src/vq.rs:1390-1454` (`ProjectionLayout`), `1586-1723` (`PreparedVq::new`), `1925-1945` (`ProjectionExecutor::new`), `1990-1998` (`matvec_hpsi_rows`); `crates/hpsi-ops/src/orientation.rs:2560-2590` (`resolve_vq_layout`).
**Call path:** `resolve_vq_layout(A)` -> `ProjectionLayout` -> `ProjectionExecutor::new(B, layout)` -> `PreparedVq::new(B, layout.geometry())` -> `matvec_rows`.
**Reproduction:** external harness; B is `embedding_table`, `resolve_vq_layout(B, ..., true)` errors, but `ProjectionExecutor::new(B, layout_A)` succeeds and `output_matches=true`.
**Impact:** a table enters the matvec path; provenance/role/assurance checks for B are skipped; the live policy and constructor docs are false for this path.
**Preconditions:** public layout from A; B has the same tensor ids and dimensions. No unsafe, no conversion, no public constructor.
**Recommendation (not implemented):** bind the layout to a reader/container identity, or revalidate the pair in `ProjectionExecutor::new`; add a regression test with two containers sharing ids.

### D15J-02 - Duplicate provenance is first-wins in the resolver (P2, FAIL)

**Severity:** P2
**Status:** FAIL
**Files/functions:** `crates/hpsi-ops/src/orientation.rs:2618-2625` (`resolve_vq_pair`), `2384-2388` (`audit_container`).
**Call path:** `resolve_vq_pair` -> `entries.iter().find(name)` -> first entry only.
**Reproduction:** container with `dup.weight` twice: first `linear_projection`, second `embedding_table`; observed `DUPLICATE_RESOLVE=OK_FIRST_WINS`.
**Impact:** contradictory provenance is accepted by the privileged resolver; the role gate sees only the first declaration; `audit_container` would call the same container invalid.
**Recommendation (not implemented):** reject duplicate names before selection, sharing the `audit_container` duplicate rule or a common provenance index.

### D15J-03 - Live documentation overclaims isolation and omits F-1d (P2, FAIL)

**Severity:** P2
**Status:** FAIL
**Files/lines:** `docs/orientation-policy.md:68-73`; `crates/hpsi-ops/src/vq.rs:1927-1931`; D-15I §3 item 8 at `docs/audits/2026-11-24-hpsi-d15i-owner-approval.md:159-161`.
**Reproduction:** grep shows F-1d only in historical audit files, not in live `README.md`, `docs/orientation-policy.md` or other current docs; D15J-01 falsifies the "never" sentence.
**Impact:** readers are told a stronger isolation property than the code provides; the accepted F-1d residual is not registered where operators read it.
**Recommendation (not implemented):** narrow the live wording to the layout-mediated path, name the F-1d raw primitive and D-18, and add the source-binding limitation; do not edit historical D-15/D-15G/D-15I documents.

### D15J-04 - CI does not run the compile-fail doctests (P2, PARTIAL)

**Severity:** P2
**Status:** PARTIAL
**File:** `.github/workflows/ci.yml:64-65`.
**Evidence:** workspace `--all-targets` log has no `Doc-tests`; `cargo test --workspace --doc` passes 8/8 locally.
**Impact:** the central compile-time evidence for D-15a-D-15d is not protected by CI; a regression could merge green.
**Recommendation (not implemented):** add `cargo test --workspace --doc` to the rust job.

### D15J-05 - `EmbeddingBinding` is a public-field report, not an encapsulated proof (P3, PARTIAL)

**Severity:** P3
**Status:** PARTIAL
**File:** `crates/hpsi-ops/src/integration.rs:469-500`; `507-515`; `1291-1299`.
**Evidence:** every binding field is `pub`; an external caller can construct an `EmbeddingBinding` literal. No public API consumes a caller-supplied binding to mint an executor: `lookup_layout` is `pub(crate)`, and `embedding_executor` uses `self.binding` and `self.reader`.
**Impact:** a forged value can misreport metadata but cannot obtain a lookup/projection capability through the public API. The type name and doc ("what proves") invite a stronger reading than the fields support.
**Recommendation (not implemented):** make fields private with getters, or document the type explicitly as a report DTO. Do not treat this as the P1 defect; it is not a capability path.

### D15J-06 - F-4 `unsafe_code = "forbid"` is inert (P3, PARTIAL, outside D-15J)

**Severity:** P3
**Status:** PARTIAL
**Files:** workspace `Cargo.toml:18-19`; no crate has `[lints] workspace = true` (`crates/hpsi-ops/Cargo.toml`, `crates/hpsi-format/Cargo.toml`, `apps/hpsi-cli/Cargo.toml`).
**Evidence:** `unsafe_code = "forbid"` is declared only at workspace level and is not inherited; a grep finds no `unsafe`/`transmute` in `crates/`.
**Impact:** no current unsafe path, but the lint does not enforce the intended guarantee and a future `unsafe` block would not be stopped by it. This is a D-18/hardening item, not a D-15J fix and not a reason to change code here.

---

## 12. Validation results

All commands ran from `C:\Users\lucas\HPSI`. Rust used `RUSTUP_TOOLCHAIN=1.85.0-x86_64-pc-windows-msvc`; `cargo` was `C:\Users\lucas\.cargo\bin\cargo.exe`.

| Command | Result |
|---|---|
| `cargo test --workspace --all-targets --no-fail-fast` | **581 passed, 0 failed, 1 ignored**, 40 suites; ignored: `container_mutation_fuzz_campaign` (on-demand campaign) |
| `cargo test --workspace --doc` | **8 passed, 0 failed, 0 ignored**, 43.25 s |
| `cargo fmt --all -- --check` | exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0 |
| `python -m unittest discover -s tests -p "test_*.py"` | **112 tests, OK** (2.461 s) |
| `python -m pytest tests -q` with `cargo` on `PATH` | **759 passed** (432.30 s) |
| `python -m pytest tests -q` without `cargo` on `PATH` | 17 failed, 61 errors, 681 passed; all failures were `FileNotFoundError: cargo` from subprocess-based tests, not product failures |

The first pytest run is recorded for transparency only. With the same PATH a CI runner provides, the full suite is green. No test was skipped or modified to obtain these results.

---

## 13. Residual risks

1. **F-1d / raw kernel (accepted D-15e):** `VqMatrixView::new` + `matvec` and `ModelReader::read_block` remain public. A caller can compute raw matvec without any layout. This is not a type conversion and is explicitly accepted; hardening is D-18. It is not fixed here.
2. **`allow_unverified=true`:** a caller can accept an unconfirmed orientation. The role gate still refuses explicit non-projections; the flag is an explicit acceptance mechanism, not a bypass.
3. **Content binding:** the binding measures payload digests but does not verify the document's declared source digest against the payload, and does not compute a container identity for `open_source`. This is correctly documented and is a limit, not a hidden guarantee.
4. **Public binding fields:** `EmbeddingBinding` can be forged as a report value, but no public method consumes a forged binding to obtain an executor.
5. **CI coverage:** compile-fail doctests are not in CI; the guarantees are only locally checked.
6. **F-4:** the unsafe-code lint is inert; no current unsafe was found.
7. **Untracked inventory:** the close count is 71 versus the gate count of 73; the audit made no deletion, and the two-entry delta remains unexplained rather than asserted harmless.

---

## 14. Recommendations (none implemented)

1. **P1:** make `ProjectionLayout` source-bound. Either carry an audited source token (reader/container fingerprint) and check it in `ProjectionExecutor::new`, or re-run provenance, role and assurance checks for the supplied reader/layout pair. Add a regression test with two containers that share ids but differ in role.
2. **P2:** reject duplicate `user.source_tensors` names in `resolve_vq_pair`; share the duplicate rule with `audit_container` so resolver and audit cannot disagree.
3. **P2:** narrow `docs/orientation-policy.md:68-73` to the layout-mediated path and register F-1d / D-18 in live documentation; correct the `ProjectionExecutor` doc's absolute "after provenance..." wording or bind the layout so it becomes true.
4. **P2:** add `cargo test --workspace --doc` to CI. Do not edit the workflow in this audit.
5. **P3:** encapsulate `EmbeddingBinding` fields or relabel it as a report DTO.
6. **D-18:** inherit the workspace `unsafe_code = "forbid"` lint in every crate, or remove the inert declaration; this is separate from D-15J.
7. **Do not start B3.6.** The P1 finding is a reason to fix the capability boundary first, not a reason to start the bridge or runtime.

---

## 15. Final statement

- **Verdict:** `CHANGES_REQUIRED`.
- **Initial audited HEAD:** `adeec153a62a368ad8430faa8381dbf20a8748f1`.
- **Final audited code HEAD:** `adeec153a62a368ad8430faa8381dbf20a8748f1`; no code commit was made by this audit.
- **Documentary commit:** this file is committed separately after inspection; its SHA is recorded in the delivery note.
- **Code/test/workflow/contract changes:** none.
- **D-15I report:** integrity confirmed, not edited; the approval act stands, but the implementation does not meet D-15I §9 criterion 5 and does not support an absolute source-binding claim.
- **F-1d:** remains as accepted residual; hardening is D-18. **F-4:** remains a lint gap; D-18. **CI doctests:** omitted; recommendation only.
- **B3.6:** not started.
